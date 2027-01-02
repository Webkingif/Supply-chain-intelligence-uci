# Supply chain intelligence (UCI Online Retail II)

Turns shop invoices into a decision about what to reorder and how much. A learning rebuild of an
existing project; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Setup

Needs Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

Then download the dataset: [data/README.md](data/README.md).

## Everyday commands

```bash
pytest                             # run the tests
ruff check . && ruff format .      # find mistakes, tidy formatting
mypy                               # check types
python -m supply_chain.data.cli data/raw/online_retail_II.xlsx      # step 1
python -m supply_chain.datasets.cli data/raw/online_retail_II.xlsx  # steps 1 and 2
python -m supply_chain.evaluation.cli                               # step 3, uses step 2's output
python -m supply_chain.evaluation.cli --boosting                    # step 7a, the same plus gradient boosting
python -m supply_chain.inventory.cli                                # step 4, uses step 2's output
python -m supply_chain.optimization.cli                             # step 5, uses step 2's output
python -m supply_chain.simulation.cli                               # step 6, uses step 2's output
python -m supply_chain.api.cli                                      # step 7b, then open http://127.0.0.1:8000/docs
streamlit run src/supply_chain/dashboard/app.py                     # step 7b, opens in your browser
```

## Roadmap

Each step is done when the real dataset gives the number shown.

- [x] 1. Ingest: 1,044,848 rows, 22,523 overlap rows dropped
- [x] 2. Demand table: 4,706 products, 2,918,787 rows
- [x] 3. Simple forecasts and evaluation: moving average WAPE 0.998
- [x] 4. Inventory formulas: order 23 units of `10001` on the sample file;
  49 of 50 products for £63,149.91 on the real one
- [x] 5. Optimizer: about £30,187 spent on 10 products
- [x] 6. Simulation: about 66% of demand met
- [x] 7a. Gradient boosting: a machine learning forecast (total-level WAPE about 0.34)
- [ ] 7b. API and dashboard: both show about 66% of demand met for the default limits
