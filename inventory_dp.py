#!/usr/bin/env python3
"""Finite-horizon inventory MDP solved with Value and Policy Iteration."""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np


HORIZON = 12
DEFAULT_STEP = 10
THETA = 1e-3


@dataclass(frozen=True)
class InventoryDatasetRow:
    """Raw CSV fields; values are parsed when preparing the MDP data."""

    CategoryName: str | None = None
    ProductName: str | None = None
    ProductDescription: str | None = None
    ProductStandardCost: str | None = None
    Profit: str | None = None
    ProductListPrice: str | None = None
    OrderDate: str | None = None
    OrderItemQuantity: str | None = None
    PerUnitPrice: str | None = None
    TotalItemQuantity: str | None = None

    @classmethod
    def from_csv_row(
        cls, row: dict[str, str | None], columns: dict[str, str | None]
    ) -> InventoryDatasetRow:
        return cls(
            **{
                field: row.get(column) if column is not None else None
                for field, column in columns.items()
            }
        )


@dataclass(frozen=True)
class ProductMonth:
    demand: float
    unit_cost: float


@dataclass(frozen=True)
class PreparedData:
    months: tuple[str, ...]
    products: dict[str, tuple[ProductMonth, ...]]
    missing_demand_filled: int
    missing_cost_filled: int


@dataclass(frozen=True)
class InventoryConfig:
    capacity: int
    initial_inventory: int
    max_order: int
    step: int


@dataclass(frozen=True)
class Transition:
    next_state: tuple[int, int]
    probability: float
    reward: float
    demand: float
    purchase_cost: float
    holding_cost: float
    shortage_cost: float
    unmet_demand: float


@dataclass
class Solution:
    values: dict[tuple[int, int], float]
    policy: dict[tuple[int, int], int]
    sweeps: int
    final_change: float
    runtime_seconds: float
    improvement_iterations: int = 0
    evaluation_sweeps: int = 0


def _normalized_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _parse_number(value: str | None) -> float | None:
    if value is None or value.strip().lower() in {"", "na", "n/a", "nan", "null", "none"}:
        return None
    cleaned = value.strip().replace(",", "").replace("$", "")
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Expected a numeric value, got {value!r}.") from exc


def _parse_month(value: str) -> str:
    text = value.strip()
    if re.fullmatch(r"\d{4}[-/]\d{1,2}", text):
        year, month = re.split(r"[-/]", text)
        month_number = int(month)
        if not 1 <= month_number <= 12:
            raise ValueError(f"Invalid month value {value!r}.")
        return f"{int(year):04d}-{month_number:02d}"
    if re.fullmatch(r"\d{1,2}", text):
        month_number = int(text)
        if 1 <= month_number <= 12:
            return f"2000-{month_number:02d}"
    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%m-%d-%Y",
        "%d-%m-%Y",
        "%d-%b-%y",
        "%b %Y",
        "%B %Y",
        "%Y %b",
        "%Y %B",
        "%b",
        "%B",
    )
    for date_format in formats:
        try:
            parsed = datetime.strptime(text, date_format)
            year = parsed.year if "%Y" in date_format or "%y" in date_format else 2000
            return f"{year:04d}-{parsed.month:02d}"
        except ValueError:
            continue
    raise ValueError(
        f"Cannot interpret {value!r} as a month. Use YYYY-MM or a date column."
    )


def _month_range(end_month: str, length: int) -> tuple[str, ...]:
    year, month = (int(part) for part in end_month.split("-"))
    result = []
    for offset in range(length - 1, -1, -1):
        absolute_month = year * 12 + month - 1 - offset
        result.append(f"{absolute_month // 12:04d}-{absolute_month % 12 + 1:02d}")
    return tuple(result)


def load_inventory_data(path: Path) -> PreparedData:
    """Load and aggregate the local CSV, using its latest 12 calendar months."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Add the local dataset at this path."
        )

    rows: list[dict[str, object]] = []
    missing_demand = 0
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("The CSV is empty or has no header row.")
        headers = {_normalized_header(name): name for name in reader.fieldnames}
        aliases = {
            "CategoryName": ("categoryname",),
            "ProductName": ("product", "productname"),
            "ProductDescription": ("productdescription",),
            "ProductStandardCost": ("costperunit", "productstandardcost"),
            "Profit": ("profit",),
            "ProductListPrice": ("productlistprice",),
            "OrderDate": ("month", "date", "orderdate", "invoicedate", "ordermonth"),
            "OrderItemQuantity": ("quantityordered", "orderitemquantity"),
            "PerUnitPrice": ("perunitprice",),
            "TotalItemQuantity": ("totalitemquantity",),
        }
        columns = {
            field: next((headers[key] for key in keys if key in headers), None)
            for field, keys in aliases.items()
        }
        required = {
            "ProductName": "product",
            "OrderItemQuantity": "quantity ordered",
            "ProductStandardCost": "cost per unit",
        }
        absent = [label for field, label in required.items() if columns[field] is None]
        if absent:
            raise ValueError(
                "CSV is missing required column(s): "
                + ", ".join(absent)
                + ". Expected Product, Quantity Ordered, Cost per Unit, "
                "and a Month or date column."
            )
        if columns["OrderDate"] is None:
            raise ValueError(
                "CSV needs a Month or date column to aggregate demand by product "
                "and month."
            )

        for line_number, row in enumerate(reader, start=2):
            if not any((value or "").strip() for value in row.values()):
                continue
            dataset_row = InventoryDatasetRow.from_csv_row(row, columns)
            product_value = (dataset_row.ProductName or "").strip()
            month_value = (dataset_row.OrderDate or "").strip()
            if not product_value or not month_value:
                raise ValueError(
                    f"CSV row {line_number} has no product or month/date value."
                )
            quantity = _parse_number(dataset_row.OrderItemQuantity)
            unit_cost = _parse_number(dataset_row.ProductStandardCost)
            if quantity is None:
                quantity = 0.0
                missing_demand += 1
            elif quantity < 0:
                raise ValueError(f"CSV row {line_number} has negative demand.")
            if unit_cost is not None and unit_cost <= 0:
                raise ValueError(f"CSV row {line_number} has a nonpositive unit cost.")
            rows.append(
                {
                    "product": product_value,
                    "month": _parse_month(month_value),
                    "demand": quantity,
                    "unit_cost": unit_cost,
                }
            )

    if not rows:
        raise ValueError("The CSV contains no usable transaction rows.")
    observed_costs = [
        float(row["unit_cost"])
        for row in rows
        if row["unit_cost"] is not None
    ]
    if not observed_costs:
        raise ValueError("No valid Cost per Unit values are available to fill missing costs.")
    
    #  Computing global average cost for filling missing unit costs
    global_cost = sum(observed_costs) / len(observed_costs)
    costs_by_product: dict[str, list[float]] = {}
    for row in rows:
        if row["unit_cost"] is not None:
            costs_by_product.setdefault(str(row["product"]), []).append(
                float(row["unit_cost"])
            )
    product_average_cost = {
        product: sum(costs) / len(costs)
        for product, costs in costs_by_product.items()
    }
    missing_cost_filled = 0
    for row in rows:
        if row["unit_cost"] is None:
            row["unit_cost"] = product_average_cost.get(
                str(row["product"]), global_cost
            )
            missing_cost_filled += 1

    months_present = sorted(str(row["month"]) for row in rows)
    months = _month_range(months_present[-1], HORIZON)
    month_set = set(months)
    demand_totals: dict[tuple[str, str], float] = {}
    cost_totals: dict[tuple[str, str], list[float]] = {}
    products = sorted(
        {
            str(row["product"])
            for row in rows
            if str(row["month"]) in month_set
        }
    )
    for row in rows:
        product = str(row["product"])
        month = str(row["month"])
        if month not in month_set:
            continue
        key = (product, month)
        demand_totals[key] = demand_totals.get(key, 0.0) + float(row["demand"])
        cost_totals.setdefault(key, []).append(float(row["unit_cost"]))

    product_data: dict[str, tuple[ProductMonth, ...]] = {}
    for product in products:
        monthly = []
        for month in months:
            key = (product, month)
            monthly.append(
                ProductMonth(
                    demand=demand_totals.get(key, 0.0),
                    unit_cost=(
                        sum(cost_totals[key]) / len(cost_totals[key])
                        if key in cost_totals
                        else product_average_cost.get(product, global_cost)
                    ),
                )
            )
        product_data[product] = tuple(monthly)
    return PreparedData(
        months=months,
        products=product_data,
        missing_demand_filled=missing_demand,
        missing_cost_filled=missing_cost_filled,
    )


def _floor_to_step(value: float, step: int) -> int:
    return int(math.floor(value / step + 1e-12)) * step


def _round_to_step(value: float, step: int) -> int:
    return int(math.floor(value / step + 0.5)) * step


def derive_config(monthly_demands: Iterable[float]) -> InventoryConfig:
    demands = tuple(float(value) for value in monthly_demands)
    if len(demands) != HORIZON:
        raise ValueError(f"Expected {HORIZON} monthly demand values.")
    maximum_demand = max(demands, default=0.0)
    average_demand = sum(demands) / len(demands)
    for step in range(DEFAULT_STEP, 0, -1):
        capacity = _floor_to_step(2 * maximum_demand, step)
        max_order = _floor_to_step(0.75 * average_demand, step)
        if capacity > 0 and max_order > 0:
            initial = min(
                capacity, _round_to_step(0.5 * average_demand, step)
            )
            return InventoryConfig(capacity, initial, max_order, step)
    raise ValueError(
        "Cannot create positive capacity and order limit from the selected "
        "product's demand; verify that its monthly demand is nonzero."
    )


class InventoryMDP:
    """12-month inventory environment and known finite MDP model."""

    def __init__(
        self,
        monthly_demands: Iterable[float],
        monthly_costs: Iterable[float],
        config: InventoryConfig,
        penalty_multiplier: float = 2.0,
        seed: int | None = None,
    ):
        self.monthly_demands = tuple(float(value) for value in monthly_demands)
        self.monthly_costs = tuple(float(value) for value in monthly_costs)
        if len(self.monthly_demands) != HORIZON or len(self.monthly_costs) != HORIZON:
            raise ValueError(f"Demand and cost data must each contain {HORIZON} months.")
        if penalty_multiplier <= 0:
            raise ValueError("Shortage penalty multiplier must be positive.")
        if config.step <= 0 or config.capacity <= 0 or config.max_order <= 0:
            raise ValueError("Step, capacity, and maximum order must be positive.")
        self.config = config
        self.penalty_multiplier = penalty_multiplier
        self.rng = np.random.default_rng(seed)
        self.state = (1, config.initial_inventory)
        self.terminated = False

    @property
    def inventory_levels(self) -> tuple[int, ...]:
        return tuple(range(0, self.config.capacity + 1, self.config.step))

    def reset(self, seed: int | None = None) -> tuple[int, int]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = (1, self.config.initial_inventory)
        self.terminated = False
        return self.state

    def get_valid_actions(self, state: tuple[int, int]) -> list[int]:
        month, inventory = state
        if not 1 <= month <= HORIZON:
            raise ValueError("Actions are only available in months 1 through 12.")
        if inventory not in self.inventory_levels:
            raise ValueError(f"Inventory {inventory} is not on the state grid.")
        upper_bound = min(self.config.max_order, self.config.capacity - inventory)
        return list(range(0, upper_bound + 1, self.config.step))

    def _demand_distribution(self, month: int) -> tuple[tuple[int, float], ...]:
        nominal = self.monthly_demands[month - 1]
        scenarios = (
            (_round_to_step(0.8 * nominal, self.config.step), 0.2),
            (_round_to_step(nominal, self.config.step), 0.6),
            (_round_to_step(1.2 * nominal, self.config.step), 0.2),
        )
        combined: Counter[int] = Counter()
        for demand, probability in scenarios:
            combined[demand] += probability
        return tuple(sorted(combined.items()))

    def _transition(
        self,
        state: tuple[int, int],
        action: int,
        demand: int,
        probability: float,
    ) -> Transition:
        month, inventory = state
        unit_cost = self.monthly_costs[month - 1]
        purchase_cost = unit_cost * action
        net_inventory = inventory + action - demand
        remaining = max(0, net_inventory)
        unmet = max(0, -net_inventory)
        holding_cost = 0.05 * unit_cost * remaining
        shortage_cost = self.penalty_multiplier * unit_cost * unmet
        next_state = (month + 1, remaining)
        total_cost = purchase_cost + holding_cost + shortage_cost
        return Transition(
            next_state=next_state,
            probability=probability,
            reward=-total_cost,
            demand=demand,
            purchase_cost=purchase_cost,
            holding_cost=holding_cost,
            shortage_cost=shortage_cost,
            unmet_demand=unmet,
        )

    def model(self, state: tuple[int, int], action: int) -> list[Transition]:
        """Aggregate scenarios with identical next states and expected rewards."""
        if action not in self.get_valid_actions(state):
            raise ValueError(f"Order {action} is not feasible in state {state}.")
        outcomes = [
            self._transition(state, action, demand, probability)
            for demand, probability in self._demand_distribution(state[0])
        ]
        grouped: dict[tuple[int, int], list[Transition]] = {}
        for outcome in outcomes:
            grouped.setdefault(outcome.next_state, []).append(outcome)
        combined = []
        for next_state, branches in grouped.items():
            probability = sum(branch.probability for branch in branches)
            weighted = lambda field: sum(
                branch.probability * getattr(branch, field) for branch in branches
            ) / probability
            combined.append(
                Transition(
                    next_state=next_state,
                    probability=probability,
                    reward=weighted("reward"),
                    demand=weighted("demand"),
                    purchase_cost=weighted("purchase_cost"),
                    holding_cost=weighted("holding_cost"),
                    shortage_cost=weighted("shortage_cost"),
                    unmet_demand=weighted("unmet_demand"),
                )
            )
        return combined

    def step(
        self, action: int
    ) -> tuple[tuple[int, int], float, bool, dict[str, float | int]]:
        if self.terminated:
            raise RuntimeError("Episode has terminated; call reset() before step().")
        if action not in self.get_valid_actions(self.state):
            raise ValueError(f"Order {action} is not feasible in state {self.state}.")
        outcomes = self._demand_distribution(self.state[0])
        index = int(
            self.rng.choice(
                len(outcomes),
                p=[probability for _, probability in outcomes],
            )
        )
        demand, probability = outcomes[index]
        transition = self._transition(self.state, action, demand, probability)
        self.state = transition.next_state
        self.terminated = self.state[0] == HORIZON + 1
        info: dict[str, float | int] = {
            "demand": transition.demand,
            "order": action,
            "purchase_cost": transition.purchase_cost,
            "holding_cost": transition.holding_cost,
            "shortage_cost": transition.shortage_cost,
            "unmet_demand": transition.unmet_demand,
        }
        return self.state, transition.reward, self.terminated, info


def _expected_return(
    mdp: InventoryMDP,
    state: tuple[int, int],
    action: int,
    values: dict[tuple[int, int], float],
) -> float:
    return sum(
        transition.probability
        * (transition.reward + values.get(transition.next_state, 0.0))
        for transition in mdp.model(state, action)
    )


def _states(mdp: InventoryMDP) -> Iterable[tuple[int, int]]:
    for month in range(1, HORIZON + 1):
        for inventory in mdp.inventory_levels:
            yield (month, inventory)


def _greedy_policy(
    mdp: InventoryMDP, values: dict[tuple[int, int], float]
) -> dict[tuple[int, int], int]:
    policy = {}
    for state in _states(mdp):
        actions = mdp.get_valid_actions(state)
        policy[state] = max(
            actions, key=lambda action: _expected_return(mdp, state, action, values)
        )
    return policy


def value_iteration(mdp: InventoryMDP, theta: float = THETA) -> Solution:
    start = time.perf_counter()
    values = {(HORIZON + 1, inventory): 0.0 for inventory in mdp.inventory_levels}
    for state in _states(mdp):
        values[state] = 0.0
    final_change = math.inf
    sweeps = 0
    while final_change >= theta:
        old_values = values.copy()
        final_change = 0.0
        for state in _states(mdp):
            best_value = max(
                _expected_return(mdp, state, action, old_values)
                for action in mdp.get_valid_actions(state)
            )
            values[state] = best_value
            final_change = max(final_change, abs(best_value - old_values[state]))
        sweeps += 1
        if sweeps > 10_000:
            raise RuntimeError("Value Iteration did not converge within 10,000 sweeps.")
    return Solution(
        values=values,
        policy=_greedy_policy(mdp, values),
        sweeps=sweeps,
        final_change=final_change,
        runtime_seconds=time.perf_counter() - start,
    )


def policy_iteration(mdp: InventoryMDP, theta: float = THETA) -> Solution:
    start = time.perf_counter()
    states = tuple(_states(mdp))
    values = {(HORIZON + 1, inventory): 0.0 for inventory in mdp.inventory_levels}
    values.update({state: 0.0 for state in states})
    policy = {state: mdp.get_valid_actions(state)[0] for state in states}
    total_evaluation_sweeps = 0
    improvement_iterations = 0
    final_change = math.inf

    while True:
        while final_change >= theta:
            old_values = values.copy()
            final_change = 0.0
            for state in states:
                updated = _expected_return(mdp, state, policy[state], old_values)
                values[state] = updated
                final_change = max(final_change, abs(updated - old_values[state]))
            total_evaluation_sweeps += 1
            if total_evaluation_sweeps > 100_000:
                raise RuntimeError(
                    "Policy evaluation did not converge within 100,000 sweeps."
                )

        stable = True
        improvement_iterations += 1
        for state in states:
            actions = mdp.get_valid_actions(state)
            improved = max(
                actions,
                key=lambda action: _expected_return(mdp, state, action, values),
            )
            if improved != policy[state]:
                policy[state] = improved
                stable = False
        if stable:
            break
        final_change = math.inf

    return Solution(
        values=values,
        policy=policy,
        sweeps=total_evaluation_sweeps,
        final_change=final_change,
        runtime_seconds=time.perf_counter() - start,
        improvement_iterations=improvement_iterations,
        evaluation_sweeps=total_evaluation_sweeps,
    )


def sample_demand_trajectories(
    mdp: InventoryMDP, runs: int, rng: np.random.Generator
) -> list[tuple[int, ...]]:
    trajectories = []
    for _ in range(runs):
        demands = []
        for month in range(1, HORIZON + 1):
            outcomes = mdp._demand_distribution(month)
            index = int(
                rng.choice(len(outcomes), p=[probability for _, probability in outcomes])
            )
            demands.append(outcomes[index][0])
        trajectories.append(tuple(demands))
    return trajectories


def evaluate_policy(
    mdp: InventoryMDP,
    policy: dict[tuple[int, int], int],
    trajectories: Iterable[tuple[int, ...]],
) -> dict[str, float | str]:
    totals: dict[str, list[float]] = {
        "purchasing_cost": [],
        "holding_cost": [],
        "shortage_cost": [],
        "total_cost": [],
        "unmet_demand": [],
        "fulfillment_percentage": [],
    }
    for demands in trajectories:
        state = (1, mdp.config.initial_inventory)
        costs = Counter()
        total_demand = 0.0
        fulfilled_demand = 0.0
        for demand in demands:
            action = policy[state]
            transition = mdp._transition(state, action, demand, 1.0)
            costs["purchasing_cost"] += transition.purchase_cost
            costs["holding_cost"] += transition.holding_cost
            costs["shortage_cost"] += transition.shortage_cost
            costs["unmet_demand"] += transition.unmet_demand
            total_demand += demand
            fulfilled_demand += demand - transition.unmet_demand
            state = transition.next_state
        totals["purchasing_cost"].append(costs["purchasing_cost"])
        totals["holding_cost"].append(costs["holding_cost"])
        totals["shortage_cost"].append(costs["shortage_cost"])
        totals["total_cost"].append(
            costs["purchasing_cost"] + costs["holding_cost"] + costs["shortage_cost"]
        )
        totals["unmet_demand"].append(costs["unmet_demand"])
        totals["fulfillment_percentage"].append(
            100.0 * fulfilled_demand / total_demand if total_demand else math.nan
        )
    results: dict[str, float | str] = {}
    for name, values in totals.items():
        if np.all(np.isnan(values)):
            results[name] = "N/A" if name == "fulfillment_percentage" else math.nan
        else:
            results[name] = float(np.nanmean(values))
    return results


def verify_hand_examples() -> None:
    mdp = InventoryMDP(
        monthly_demands=[120.0] * HORIZON,
        monthly_costs=[100.0] * HORIZON,
        config=InventoryConfig(capacity=200, initial_inventory=50, max_order=80, step=10),
    )
    transitions = mdp.model((1, 50), 80)
    expected = (
        (30, 0.2, 8_150.0, 0),
        (10, 0.6, 8_050.0, 0),
        (0, 0.2, 10_000.0, 10),
    )
    if len(transitions) != len(expected):
        raise AssertionError(
            f"Hand example produced {len(transitions)} outcomes; "
            f"expected {len(expected)}."
        )
    expected_reward = 0.0
    for transition, (inventory, probability, cost, unmet) in zip(
        transitions, expected
    ):
        actual_cost = -transition.reward
        if (
            transition.next_state[1] != inventory
            or transition.unmet_demand != unmet
            or not math.isclose(transition.probability, probability, abs_tol=1e-9)
            or not math.isclose(actual_cost, cost, abs_tol=1e-9)
        ):
            raise AssertionError(
                f"Hand example failed for next inventory {inventory}: expected "
                f"probability {probability}, cost {cost}, and unmet demand {unmet}; "
                f"got probability {transition.probability}, cost {actual_cost}, "
                f"and unmet demand {transition.unmet_demand}."
            )
        expected_reward += transition.probability * transition.reward
    if not math.isclose(expected_reward, -8_460.0, abs_tol=1e-9):
        raise AssertionError(
            f"Hand example expected immediate reward -8460, got {expected_reward}."
        )
    print(
        "Hand-worked example verified: costs 8150, 8050, and 10000; "
        "expected immediate reward -8460."
    )


def _safe_name(value: str) -> str:
    result = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return result or "product"


def save_heatmaps(
    mdp: InventoryMDP, solution: Solution, product: str, output_dir: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = mdp.inventory_levels
    orders = np.array(
        [[solution.policy[(month, inventory)] for inventory in levels]
         for month in range(1, HORIZON + 1)]
    )
    values = np.array(
        [[solution.values[(month, inventory)] for inventory in levels]
         for month in range(1, HORIZON + 1)]
    )
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for axis, matrix, title, colorbar_label in (
        (axes[0], orders, "Optimal order quantity", "Order"),
        (axes[1], values, "Optimal state value", "Expected reward"),
    ):
        image = axis.imshow(matrix, aspect="auto", origin="upper", interpolation="nearest")
        axis.set_title(title)
        axis.set_xlabel("Opening inventory")
        axis.set_ylabel("Month")
        axis.set_xticks(range(len(levels)))
        axis.set_xticklabels(levels, rotation=45)
        axis.set_yticks(range(HORIZON))
        axis.set_yticklabels(range(1, HORIZON + 1))
        figure.colorbar(image, ax=axis, label=colorbar_label)
    figure.suptitle(product)
    output_path = output_dir / f"{_safe_name(product)}_heatmaps.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_assignment(
    group: int,
    dataset_path: Path,
    output_dir: Path,
    simulation_runs: int = 100,
) -> None:
    if group < 0:
        raise ValueError("Group number must be a nonnegative integer.")
    if simulation_runs < 100:
        raise ValueError("At least 100 simulation trajectories are required.")

    random.seed(group)
    np.random.seed(group)
    print(f"Execution timestamp: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(f"Virtual Machine ID: {os.environ.get('VM_ID', os.environ.get('VIRTUAL_MACHINE_ID', 'not-provided'))}")
    print("Assignment scope: Part 2 - Dynamic Programming only")
    print(f"Group: {group}")
    print(f"Dataset: {dataset_path}")

    prepared = load_inventory_data(dataset_path)
    product_count = (group % 3) + 2
    available_products = sorted(prepared.products)
    if product_count > len(available_products):
        raise ValueError(
            f"Group {group} requires {product_count} distinct products, but the "
            f"dataset contains only {len(available_products)}."
        )
    selected_products = random.sample(available_products, product_count)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Selected products ({product_count}): {', '.join(selected_products)}")
    print(f"Monthly horizon: {', '.join(prepared.months)}")
    print(
        "Filled missing values: "
        f"demand={prepared.missing_demand_filled}, cost={prepared.missing_cost_filled}"
    )

    result_rows: list[dict[str, object]] = []
    config_rows: list[dict[str, object]] = []
    sensitivity_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(group)

    for product_index, product in enumerate(selected_products):
        product_months = prepared.products[product]
        demands = [item.demand for item in product_months]
        costs = [item.unit_cost for item in product_months]
        config = derive_config(demands)
        mdp = InventoryMDP(demands, costs, config, seed=group + product_index)
        trajectories = sample_demand_trajectories(mdp, simulation_runs, rng)

        print(f"\nProduct: {product}")
        print(
            f"  Capacity={config.capacity}, initial_inventory={config.initial_inventory}, "
            f"max_order={config.max_order}, step={config.step}"
        )
        print(
            f"  Average demand={sum(demands) / HORIZON:.3f}, "
            f"maximum monthly demand={max(demands):.3f}, "
            f"average unit cost={sum(costs) / HORIZON:.3f}"
        )
        vi = value_iteration(mdp)
        pi = policy_iteration(mdp)
        print(
            f"  VI: sweeps={vi.sweeps}, final_change={vi.final_change:.6g}, "
            f"runtime={vi.runtime_seconds:.6f}s, "
            f"initial_value={vi.values[(1, config.initial_inventory)]:.6f}"
        )
        print(
            f"  PI: improvement_iterations={pi.improvement_iterations}, "
            f"evaluation_sweeps={pi.evaluation_sweeps}, "
            f"runtime={pi.runtime_seconds:.6f}s, "
            f"initial_value={pi.values[(1, config.initial_inventory)]:.6f}"
        )

        product_config: dict[str, object] = {
            "product": product,
            "months": "|".join(prepared.months),
            "capacity": config.capacity,
            "initial_inventory": config.initial_inventory,
            "max_order": config.max_order,
            "step": config.step,
            "average_monthly_demand": sum(demands) / HORIZON,
            "maximum_monthly_demand": max(demands),
            "average_unit_cost": sum(costs) / HORIZON,
        }
        config_rows.append(product_config)

        for algorithm, solution in (("VI", vi), ("PI", pi)):
            metrics = evaluate_policy(mdp, solution.policy, trajectories)
            bellman_sweeps = (
                solution.sweeps
                if algorithm == "VI"
                else solution.evaluation_sweeps
            )
            fulfillment = metrics["fulfillment_percentage"]
            fulfillment_text = (
                f"{fulfillment:.2f}%"
                if isinstance(fulfillment, (float, int))
                else fulfillment
            )
            result = {
                "product": product,
                "algorithm": algorithm,
                "bellman_update_sweeps": bellman_sweeps,
                "improvement_iterations": solution.improvement_iterations,
                "runtime_seconds": solution.runtime_seconds,
                "initial_state_value": solution.values[(1, config.initial_inventory)],
                **metrics,
            }
            result_rows.append(result)
            print(
                f"  {algorithm} simulated mean costs: purchase="
                f"{metrics['purchasing_cost']:.2f}, holding={metrics['holding_cost']:.2f}, "
                f"shortage={metrics['shortage_cost']:.2f}, total={metrics['total_cost']:.2f}; "
                f"unmet={metrics['unmet_demand']:.2f}, "
                f"fulfillment={fulfillment_text}"
            )
        heatmap_path = save_heatmaps(mdp, vi, product, output_dir)
        print(f"  VI policy/value heatmaps: {heatmap_path}")

        if product_index == 0:
            high_penalty_mdp = InventoryMDP(
                demands, costs, config, penalty_multiplier=5.0, seed=group
            )
            high_penalty_solution = value_iteration(high_penalty_mdp)
            changed_states = sum(
                vi.policy[state] != high_penalty_solution.policy[state]
                for state in vi.policy
            )
            sensitivity_rows.append(
                {
                    "product": product,
                    "baseline_penalty_multiple": 2.0,
                    "high_penalty_multiple": 5.0,
                    "baseline_initial_value": vi.values[(1, config.initial_inventory)],
                    "high_penalty_initial_value": high_penalty_solution.values[
                        (1, config.initial_inventory)
                    ],
                    "states_with_changed_order": changed_states,
                    "total_nonterminal_states": len(vi.policy),
                }
            )
            print(
                f"  Penalty sensitivity (5x unit purchase cost): "
                f"initial_value={high_penalty_solution.values[(1, config.initial_inventory)]:.6f}, "
                f"changed policy states={changed_states}/{len(vi.policy)}"
            )

    result_fields = [
        "product",
        "algorithm",
        "bellman_update_sweeps",
        "improvement_iterations",
        "runtime_seconds",
        "initial_state_value",
        "purchasing_cost",
        "holding_cost",
        "shortage_cost",
        "total_cost",
        "unmet_demand",
        "fulfillment_percentage",
    ]
    _write_csv(output_dir / "comparison.csv", result_fields, result_rows)
    _write_csv(
        output_dir / "product_configurations.csv",
        list(config_rows[0]),
        config_rows,
    )
    _write_csv(
        output_dir / "penalty_sensitivity.csv",
        list(sensitivity_rows[0]),
        sensitivity_rows,
    )
    print(f"\nSaved results and figures to: {output_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Part 2 of the DRL lab assignment: inventory Dynamic Programming."
    )
    parser.add_argument("--group", required=True, type=int, help="Your group number G.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/InventoryDataset.csv"),
        help="Local CSV path (default: dataset/InventoryDataset.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV summaries and heatmaps (default: outputs).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Paired demand trajectories for policy evaluation (minimum 100).",
    )
    parser.add_argument(
        "--verify-examples",
        action="store_true",
        help="Verify three hand-worked cost examples from the assignment.",
    )
    args = parser.parse_args(argv)
    try:
        if args.verify_examples:
            verify_hand_examples()
        run_assignment(args.group, args.data, args.output, args.runs)
    except (FileNotFoundError, ValueError, RuntimeError, AssertionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
