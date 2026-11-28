"""Demand forecasting: naive / seasonal-naive / gradient boosting vs. LSTM.

Usage:
    python src/train.py --data data/train.csv            # real data (Kaggle)
    python src/train.py --demo                           # synthetic smoke test

Expected CSV columns: date, sales (optional: store, item -> aggregated to daily total,
or filter with --store / --item).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingRegressor


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_demo_series(n=1200, seed=0):
    """Synthetic daily sales: trend + weekly + yearly seasonality + noise. Smoke test only."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 100 + 0.05 * t + 15 * np.sin(2 * np.pi * t / 7) + 25 * np.sin(2 * np.pi * t / 365) + rng.normal(0, 5, n)
    return pd.Series(y, index=pd.date_range("2020-01-01", periods=n, freq="D"), name="sales")


def load_series(path, store=None, item=None):
    df = pd.read_csv(path, parse_dates=["date"])
    if store is not None and "store" in df:
        df = df[df["store"] == store]
    if item is not None and "item" in df:
        df = df[df["item"] == item]
    return df.groupby("date")["sales"].sum().sort_index().astype(float)


def make_windows(values, lookback, horizon=1):
    X, y = [], []
    for i in range(len(values) - lookback - horizon + 1):
        X.append(values[i:i + lookback])
        y.append(values[i + lookback + horizon - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def metrics(y_true, y_pred):
    err = np.asarray(y_true) - np.asarray(y_pred)
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2)))}


class LSTMForecaster(nn.Module):
    def __init__(self, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1]).squeeze(-1)


def train_lstm(Xtr, ytr, Xva, yva, epochs, lr, batch, device):
    model = LSTMForecaster().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    Xva_t, yva_t = torch.tensor(Xva).to(device), torch.tensor(yva).to(device)
    best, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb, yb = Xtr_t[idx].to(device), ytr_t[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xva_t), yva_t).item()
        if val < best:
            best = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 5 == 0:
            print(f"epoch {ep + 1:3d}  val_mse(scaled)={val:.5f}")
    model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--demo", action="store_true", help="use synthetic data (smoke test only)")
    ap.add_argument("--store", type=int, default=None)
    ap.add_argument("--item", type=int, default=None)
    ap.add_argument("--lookback", type=int, default=28)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    if args.demo:
        series = make_demo_series()
    elif args.data:
        series = load_series(args.data, args.store, args.item)
    else:
        raise SystemExit("Provide --data path/to/train.csv or use --demo")

    values = series.values
    n = len(values)
    # Chronological split 70 / 15 / 15 (never shuffle time series)
    n_train, n_val = int(n * 0.70), int(n * 0.15)
    mean, std = values[:n_train].mean(), values[:n_train].std() + 1e-8  # fit scaler on train only
    scaled = (values - mean) / std

    L = args.lookback
    X, y = make_windows(scaled, L)
    # window i predicts index i+L
    target_idx = np.arange(L, n)
    tr, va, te = target_idx < n_train, (target_idx >= n_train) & (target_idx < n_train + n_val), target_idx >= n_train + n_val
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]

    results = {}
    y_true = yte * std + mean

    # Baseline 1: naive (yesterday)
    results["naive_last_value"] = metrics(y_true, Xte[:, -1] * std + mean)
    # Baseline 2: seasonal naive (same weekday last week)
    results["seasonal_naive_7d"] = metrics(y_true, Xte[:, -7] * std + mean)
    # Baseline 3: gradient boosting on lag window
    gbr = GradientBoostingRegressor(random_state=args.seed).fit(Xtr, ytr)
    results["gradient_boosting"] = metrics(y_true, gbr.predict(Xte) * std + mean)
    # Deep model: LSTM
    model = train_lstm(Xtr, ytr, Xva, yva, args.epochs, args.lr, args.batch, device)
    model.eval()
    with torch.no_grad():
        lstm_pred = model(torch.tensor(Xte).to(device)).cpu().numpy()
    results["lstm"] = metrics(y_true, lstm_pred * std + mean)

    meta = {"data": "synthetic-demo" if args.demo else args.data, "n_points": int(n),
            "test_points": int(len(yte)), "lookback": L, "epochs": args.epochs, "seed": args.seed}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)

    print("\n" + json.dumps({"meta": meta, "results": results}, indent=2))

    plt.figure(figsize=(11, 4))
    k = min(120, len(y_true))
    plt.plot(y_true[:k], label="actual")
    plt.plot((lstm_pred * std + mean)[:k], label="LSTM")
    plt.plot((Xte[:, -7] * std + mean)[:k], label="seasonal naive", alpha=0.6)
    plt.title("Forecast vs actual (test set, first %d steps)" % k)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "forecast.png"), dpi=130)


if __name__ == "__main__":
    main()
