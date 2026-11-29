import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

DATA = Path(__file__).resolve().parent.parent / "data"
LAGS = 120
CANDLE_LAGS = 20
VOL_WINDOW = 100
HORIZON = 1
K = 0.25
CONFIDENT_SHARE = 0.1
CONFIDENCE_WINDOW = 720
TEST_START = np.datetime64("2025-01-01")


def features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return feature rows for every candle with enough contiguous history, and their row indices."""
    o, h, l, c, v = (df[k].to_numpy() for k in ["open", "high", "low", "close", "volume"])
    log_ret = np.concatenate([[0.0], np.log(c[1:] / c[:-1])])
    vol_all = pd.Series(log_ret).rolling(VOL_WINDOW).std().to_numpy()
    vol_mean = pd.Series(v).rolling(VOL_WINDOW).mean().to_numpy()
    segment = (df["open_time"].diff() != pd.Timedelta("1h")).cumsum().to_numpy()

    ids = np.arange(LAGS, len(df))
    ids = ids[segment[ids - LAGS] == segment[ids]]
    vol = vol_all[ids]
    body, upper, lower = (c - o) / c, (h - np.maximum(o, c)) / c, (np.minimum(o, c) - l) / c
    X = np.column_stack(
        [log_ret[ids - j] / vol for j in range(LAGS)]
        + [x[ids - j] / vol for x in (body, upper, lower) for j in range(CANDLE_LAGS)]
        + [np.log((v[ids - j] + 1) / (vol_mean[ids] + 1)) for j in range(CANDLE_LAGS)]
        + [vol]
    )
    return X, ids


def build_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_leaf_nodes=15,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def rolling_confident(score: np.ndarray) -> np.ndarray:
    """Mark predictions in the top share of the previous window's scores, using only past values."""
    cutoff = pd.Series(score).shift(1).rolling(CONFIDENCE_WINDOW).quantile(1 - CONFIDENT_SHARE).to_numpy()
    return score >= cutoff


def accuracy(pred_up: np.ndarray, up: np.ndarray) -> dict:
    acc = float((pred_up == up).mean())
    return {"acc": round(acc, 4), "ci95": round(1.96 * np.sqrt(acc * (1 - acc) / len(up)), 4), "n": int(len(up))}


def evaluate(p_up: np.ndarray, up: np.ndarray, prev: dict, vol: np.ndarray, train_up_rate: float) -> dict:
    confident = rolling_confident(np.abs(p_up - 0.5))
    rev_confident = {h: rolling_confident(np.abs(prev[h]) / vol) for h in prev}
    return {
        "all": {
            "model": accuracy(p_up > 0.5, up),
            "always_up": accuracy(np.ones_like(up), up),
            "train_majority": accuracy(np.full_like(up, int(train_up_rate >= 0.5)), up),
            **{f"reversal_{h}": accuracy(prev[h] <= 0, up) for h in prev},
        },
        "confident": {
            "coverage": round(float(confident.mean()), 4),
            "model": accuracy(p_up[confident] > 0.5, up[confident]),
            **{f"reversal_{h}_biggest_moves": accuracy(prev[h][m] <= 0, up[m]) for h, m in rev_confident.items()},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--walk-forward", action="store_true", help="Report yearly walk-forward results before the test period.")
    args = parser.parse_args()

    df = pd.read_parquet(DATA / f"btcusdt_{args.interval}.parquet")
    X, ids = features(df)
    ids, X = ids[ids + HORIZON < len(df)], X[ids + HORIZON < len(df)]
    c = df["close"].to_numpy()
    segment = (df["open_time"].diff() != pd.Timedelta(args.interval)).cumsum().to_numpy()
    keep = segment[ids] == segment[ids + HORIZON]
    X, ids = X[keep], ids[keep]

    ret = c[ids + HORIZON] / c[ids] - 1
    up = (ret > 0).astype(int)
    vol = X[:, -1]
    prev = {1: np.log(c[ids] / c[ids - 1]), 4: np.log(c[ids] / c[ids - 4])}
    start = df["open_time"].dt.tz_localize(None).to_numpy()[ids]
    label_end = df["open_time"].dt.tz_localize(None).to_numpy()[ids + HORIZON]
    clear = np.abs(ret) >= K * vol * np.sqrt(HORIZON)

    if args.walk_forward:
        for year in range(2020, 2025):
            tr = (label_end < np.datetime64(f"{year}-01-01")) & clear
            te = (start >= np.datetime64(f"{year}-01-01")) & (start < np.datetime64(f"{year + 1}-01-01"))
            te &= label_end < TEST_START
            p = build_model().fit(X[tr], up[tr]).predict_proba(X[te])[:, 1]
            m = evaluate(p, up[te], {h: x[te] for h, x in prev.items()}, vol[te], up[tr].mean())
            print(year, json.dumps({"all": m["all"]["model"]["acc"], "reversal_1": m["all"]["reversal_1"]["acc"],
                                    "confident": m["confident"]["model"]["acc"], "coverage": m["confident"]["coverage"],
                                    "reversal_1_biggest": m["confident"]["reversal_1_biggest_moves"]["acc"]}))
        return

    tr = (label_end < TEST_START) & clear
    te = start >= TEST_START
    model = build_model().fit(X[tr], up[tr])
    p = model.predict_proba(X[te])[:, 1]

    years = pd.DatetimeIndex(start[te]).year.to_numpy()
    metrics = {"test": evaluate(p, up[te], {h: x[te] for h, x in prev.items()}, vol[te], up[tr].mean())}
    for year in np.unique(years):
        m = years == year
        metrics[str(year)] = evaluate(p[m], up[te][m], {h: x[te][m] for h, x in prev.items()}, vol[te][m], up[tr].mean())

    out = DATA / "models" / args.interval
    out.mkdir(parents=True, exist_ok=True)
    (out / "gbm.pkl").write_bytes(pickle.dumps(model))
    (out / "metrics_test.json").write_text(json.dumps(metrics, indent=2))
    print(f"train {tr.sum()}  test {te.sum()} ({pd.Timestamp(start[te][0])} → {pd.Timestamp(start[te][-1])})")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
