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
Kaggle: [Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only) (`train.csv`). Put it at `data/train.csv`. Any CSV with `date` and `sales` columns works.

## Run
```bash
pip install -r requirements.txt
python train.py --data data/train.csv --store 1 --item 1 --epochs 40
python train.py --demo      # synthetic smoke test, checks the code runs (not a benchmark)
```
Outputs `reports/results.json` and `reports/forecast.png`.

## Results
> Fill in after running on the real dataset (numbers from `reports/results.json`).

| Model | MAE | RMSE |
|---|---|---|
| Naive (last value) | | |
| Seasonal naive (7d) | | |
| Gradient boosting | | |
| LSTM | | |

## Ideas to extend
Add calendar/promotion features, multi-step forecasting, a Temporal CNN / Transformer, or a Streamlit demo.

## Tech
Python, PyTorch, scikit-learn, pandas, matplotlib.
