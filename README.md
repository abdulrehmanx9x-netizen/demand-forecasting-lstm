# Demand Forecasting: LSTM vs. Classical Baselines

Forecasting daily retail/automotive-style sales with a PyTorch LSTM, benchmarked against naive, seasonal-naive and gradient-boosting baselines using a strict chronological split.

**Why this matters:** demand forecasts drive inventory, staffing and sales targets. A deep model is only worth deploying if it beats simple baselines, so this project compares against them honestly.

## Approach
- Daily sales aggregated from `date, store, item, sales` records (or filtered to one store/item).
- Chronological **70/15/15** train/val/test split. No shuffling and the scaler is fit on the training set only (no leakage).
- Sliding window of 28 days to predict the next day.
- Models: last-value naive, 7-day seasonal naive, `GradientBoostingRegressor`, 2-layer LSTM (early-stopped on validation loss).
- Metrics: MAE and RMSE on the held-out test period.

## Data
Real retail data from the **M5 (Walmart) competition**, via the public Hugging Face repo [`autogluon/chronos_datasets`](https://huggingface.co/datasets/autogluon/chronos_datasets) (subset `m5`), no login required. Used here: total daily unit sales for store `CA_1` summed over all 3,049 items, 1,969 days (2011-01-29 to 2016-06-19). Any CSV with `date` and `sales` columns works (e.g. the Kaggle Store Item Demand `train.csv`).

Build the CSV:
```python
import numpy as np, pandas as pd
from datasets import load_dataset
d = load_dataset('autogluon/chronos_datasets', 'm5', split='train')
d = d.filter(lambda s: s == 'CA_1', input_columns=['store_id'])
T = max(len(t) for t in d['timestamp'])
ts = pd.to_datetime([x for x in d['timestamp'] if len(x) == T][0])
tot = np.zeros(T)
for a in d['target']:                      # series are right-aligned (items launch at different dates)
    tot[T-len(a):] += np.nan_to_num(np.array(a, dtype=float))
pd.DataFrame({'date': ts, 'sales': tot}).to_csv('data/train.csv', index=False)
```

## Run
```bash
pip install -r requirements.txt
python train.py --data data/train.csv --store 1 --item 1 --epochs 40
python train.py --demo      # synthetic smoke test, checks the code runs (not a benchmark)
```
Outputs `reports/results.json` and `reports/forecast.png`.

## Results
Real M5 data (store CA_1, daily total units), chronological 70/15/15 split, 28-day lookback, one-step-ahead forecast, 60 epochs, seed 42. Test set: the last 296 days. Units are items sold per day.

| Model | MAE | RMSE |
|---|---|---|
| Naive (last value) | 713.4 | 955.0 |
| Seasonal naive (7d) | 436.6 | 615.1 |
| Gradient boosting | 317.2 | **459.9** |
| LSTM | **306.7** | 467.2 |

**Takeaways**
- Both learned models cut error by roughly 30% vs. the strong seasonal-naive baseline, so learning clearly helps here.
- The LSTM has the best MAE, while gradient boosting has the best RMSE. With one series, one seed and one test window, the two are effectively tied, so I would not claim the deep model wins.
- Likely improvements: calendar/holiday and price features (M5 provides them), multi-step forecasting, multiple seeds for a confidence range, and per-item or hierarchical models.

## Ideas to extend
Add calendar/promotion features, multi-step forecasting, a Temporal CNN / Transformer, or a Streamlit demo.

## Tech
Python, PyTorch, scikit-learn, pandas, matplotlib.
