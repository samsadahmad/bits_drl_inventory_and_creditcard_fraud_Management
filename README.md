# Inventory Management: Dynamic Programming

This project implements **Part 2 only** of the DRL Lab Assignment 1 problem
statement. It solves one finite-horizon, 12-month inventory MDP per
group-selected product using Value Iteration (VI) and Policy Iteration (PI).
The MAB part is not included.

## Local dataset

The default dataset is `dataset/InventoryDataset.csv`. The CSV must contain:

| Column | Meaning |
| --- | --- |
| `Product` | Product identifier |
| `Quantity Ordered` | Demand quantity for the row |
| `Cost per Unit` | Unit purchase cost |
| `Month` or date column | Month associated with the row |

For the supplied dataset, the corresponding columns are `ProductName`,
`OrderItemQuantity`, `ProductStandardCost`, and `OrderDate`. The model uses
`ProductStandardCost` as unit purchase cost rather than `PerUnitPrice` or
`ProductListPrice`; this is an explicit modeling assumption.

`InventoryDatasetRow` represents all ten CSV columns as raw text, including
optional columns not used by the MDP. `ProductMonth` holds aggregated demand
and unit cost, while `InventoryConfig` holds derived MDP settings rather than
dataset columns.

The month/date header can be `Month`, `Date`, `Order Date`, `Invoice Date`, or
`Order Month`. Dates such as `YYYY-MM`, `YYYY-MM-DD`, and common slash-separated
dates and `DD-Mon-YY` dates are accepted. A month/date field is required because the assignment
aggregates records by product and month.

Rows are aggregated by summing quantities and taking the arithmetic mean of
unit costs. Missing quantities are treated as zero. Missing unit costs are
filled using the mean observed unit cost for that product, falling back to the
overall observed mean if that product has no usable cost. Calendar months with
no product rows have zero demand and use that product's average unit cost. The
latest 12 calendar months ending at the latest date in the CSV form the horizon.
The loader reports how many missing quantity and cost values it filled.

The loader reads the CSV locally; it does not access Google Drive or send data
anywhere.

## Setup and run

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python inventory_dp.py --group YOUR_GROUP_NUMBER
```

For example:

```bash
python3 inventory_dp.py --group 7
```

At least 100 paired demand trajectories are evaluated by default. Change the
count with `--runs` (values below 100 are rejected). Set `VM_ID` in the
environment to print the Prayogshala VM ID at the start of execution.

```bash
VM_ID=your-vm-id python3 inventory_dp.py --group 7
```

The script seeds Python's `random` and NumPy with the group number, selects
`(G mod 3) + 2` distinct products, and uses the same simulated demand paths to
compare VI and PI. Outputs are written to `outputs/` by default:

- `comparison.csv`: convergence/runtime and paired-simulation metrics for VI and PI.
- `product_configurations.csv`: selected products and derived inventory settings.
- `penalty_sensitivity.csv`: VI results with shortage penalty increased from
  2x to 5x unit purchase cost for one product.
- `<product>_heatmaps.png`: optimal order quantity and state-value heatmaps.

Run the statement's three hand-worked cost checks with:

```bash
python3 inventory_dp.py --group 7 --verify-examples
```

## MDP implemented

- State: `(month, opening_inventory)`, with months 1 through 12 and terminal
  month 13.
- Feasible orders: multiples of `Delta`, from zero through
  `min(Xmax, capacity - opening_inventory)`.
- Demand: rounded `0.8 * nominal`, `nominal`, and `1.2 * nominal` outcomes
  with probabilities `0.2`, `0.6`, and `0.2`; equal rounded outcomes have
  their probabilities combined.
- Transition: `next_inventory = max(0, opening_inventory + order - demand)`.
- Reward: negative purchase, holding, and shortage costs; holding cost is
  `0.05 * unit_cost`, and the default shortage penalty is `2 * unit_cost`.
- Discount: `gamma = 1`; terminal values are zero.
- Capacity: floor `2 * maximum monthly demand` to a multiple of `Delta`.
- Maximum order: floor `0.75 * average monthly demand` to a multiple of
  `Delta`; `Delta` starts at 10 and is reduced by 1 as needed to keep both
  capacity and maximum order positive.
- Initial inventory: round `0.5 * average monthly demand` to the nearest
  multiple of `Delta`, capped at capacity.

VI uses synchronous Bellman updates. PI begins with zero-order actions,
iteratively evaluates its policy, and improves it using the same lowest-order
tie-break rule as VI. Both use `theta = 1e-3`.

## Reporting and discussion

Use the generated configuration and results in the submission. Explain the
state/action spaces, transition and reward model, missing-value choices, and
the effects of changing `Delta`. Compare VI and PI by update sweeps, runtime,
initial-state value, simulated cost components, unmet demand, and fulfillment.
Discuss why equal optimal values can coexist with different optimal policies,
how a higher shortage penalty changes orders, why shared capacity or budget
couples product MDPs and increases state-space complexity, and why Dynamic
Programming requires known transition and reward models. Include your
Prayogshala execution timestamp, VM ID, and timestamped screenshots when
submitting.
