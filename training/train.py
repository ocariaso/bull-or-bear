import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

DATA = Path(__file__).resolve().parent.parent / "data"
WEB = Path(__file__).resolve().parent.parent / "web"
LAGS = 120
CANDLE_LAGS = 20
VOL_WINDOW = 100
HORIZON = 1
K = 0.25
CONFIDENT_SHARE = 0.1
CONFIDENCE_WINDOW = 720
TEST_MONTHS = 36
RECENT_MONTHS = 12
GATE_COVERAGE = (0.07, 0.13)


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


def rolling_cutoff(score: np.ndarray) -> np.ndarray:
    """Return the score needed to be in the top share of the previous window, using only past values."""
    return pd.Series(score).shift(1).rolling(CONFIDENCE_WINDOW).quantile(1 - CONFIDENT_SHARE).to_numpy()


def rolling_confident(score: np.ndarray) -> np.ndarray:
    return score >= rolling_cutoff(score)


def accuracy(pred_up: np.ndarray, up: np.ndarray) -> dict:
    if len(up) == 0:
        return {"acc": None, "ci95": None, "n": 0}
    acc = float((pred_up == up).mean())
    return {"acc": round(acc, 4), "ci95": round(1.96 * np.sqrt(acc * (1 - acc) / len(up)), 4), "n": int(len(up))}


def evaluate(p_up: np.ndarray, up: np.ndarray, prev: dict, vol: np.ndarray, train_up_rate: float,
             mask: np.ndarray | None = None) -> dict:
    """Score the model and baselines, optionally on a slice whose confidence cutoffs come from the full history."""
    score = np.abs(p_up - 0.5)
    cutoff = rolling_cutoff(score)
    confident, low = score >= cutoff, score < cutoff
    rev_confident = {h: rolling_confident(np.abs(prev[h]) / vol) for h in prev}
    if mask is not None:
        p_up, up, confident, low = p_up[mask], up[mask], confident[mask], low[mask]
        prev = {h: x[mask] for h, x in prev.items()}
        rev_confident = {h: m[mask] for h, m in rev_confident.items()}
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
        "low_confidence": {
            "coverage": round(float(low.mean()), 4),
            "model": accuracy(p_up[low] > 0.5, up[low]),
        },
    }


def check_gate(m: dict) -> list[str]:
    """Return the reasons a model fails the release bar, or an empty list if it passes."""
    problems = []
    conf, everything = m["confident"], m["all"]
    rule = max(v["acc"] for k, v in conf.items() if k.startswith("reversal"))
    if conf["model"]["acc"] - conf["model"]["ci95"] <= rule:
        problems.append(f"High-confidence accuracy {conf['model']['acc']:.1%} ± {conf['model']['ci95']:.1%} is not clearly above the simple rule ({rule:.1%}).")
    best = max(v["acc"] for k, v in everything.items() if k != "model")
    if everything["model"]["acc"] < best - everything["model"]["ci95"]:
        problems.append(f"Overall accuracy {everything['model']['acc']:.1%} is clearly below the best baseline ({best:.1%}).")
    if not GATE_COVERAGE[0] <= conf["coverage"] <= GATE_COVERAGE[1]:
        problems.append(f"High-confidence coverage {conf['coverage']:.1%} is outside {GATE_COVERAGE[0]:.0%}–{GATE_COVERAGE[1]:.0%}.")
    return problems


def summary(m: dict, recent: dict, interval: str, period: str, problems: list[str]) -> str:
    conf, low, everything = m["confident"], m["low_confidence"], m["all"]
    recent_rule = max(v["acc"] for k, v in recent["confident"].items() if k.startswith("reversal"))
    recent_acc = recent["confident"]["model"]
    rule = max(v["acc"] for k, v in conf.items() if k.startswith("reversal"))
    best = max(v["acc"] for k, v in everything.items() if k != "model")
    rows = [
        f"## {interval} model check: {'PASS' if not problems else 'FAIL'}",
        f"Tested on {period}, data the model never saw.",
        "",
        "| | Model | Best simple rule |",
        "|---|---|---|",
        f"| High confidence ({conf['coverage']:.1%} of hours) | {conf['model']['acc']:.1%} ± {conf['model']['ci95']:.1%} | {rule:.1%} |",
        f"| Low confidence | {low['model']['acc']:.1%} ± {low['model']['ci95']:.1%} | |",
        f"| All hours | {everything['model']['acc']:.1%} ± {everything['model']['ci95']:.1%} | {best:.1%} |",
        f"| Early warning: high confidence, last {RECENT_MONTHS} months | {recent_acc['acc']:.1%} ± {recent_acc['ci95']:.1%} | {recent_rule:.1%} |",
    ]
    return "\n".join(rows + ([""] + [f"- {p}" for p in problems] if problems else [])) + "\n"


def export_model(model: HistGradientBoostingClassifier, interval: str, tested: dict, period: str, trained_through: pd.Timestamp) -> dict:
    """Convert the fitted trees and the settings the browser needs into plain JSON."""
    trees = []
    for (tree,) in model._predictors:
        n = tree.nodes
        trees.append({k: n[f].tolist() for k, f in [("feature", "feature_idx"), ("threshold", "num_threshold"),
                                                     ("left", "left"), ("right", "right"), ("value", "value")]}
                     | {"leaf": n["is_leaf"].astype(bool).tolist()})
    return {
        "interval": interval,
        "horizon": HORIZON,
        "lags": LAGS,
        "candle_lags": CANDLE_LAGS,
        "vol_window": VOL_WINDOW,
        "confidence_window": CONFIDENCE_WINDOW,
        "confident_share": CONFIDENT_SHARE,
        "trained_through": trained_through.isoformat() + "Z",
        "tested": {
            "period": period,
            "coverage": tested["confident"]["coverage"],
            "confident_accuracy": tested["confident"]["model"]["acc"],
            "confident_ci95": tested["confident"]["model"]["ci95"],
            "low_confidence_accuracy": tested["low_confidence"]["model"]["acc"],
            "low_confidence_ci95": tested["low_confidence"]["model"]["ci95"],
            "baseline_accuracy": max(v["acc"] for k, v in tested["confident"].items() if k.startswith("reversal")),
        },
        "baseline": float(model._baseline_prediction.ravel()[0]),
        "trees": trees,
    }


def predict_exported(exported: dict, X: np.ndarray) -> np.ndarray:
    """Score the JSON trees with plain numpy, the same way the browser will."""
    raw = np.full(len(X), exported["baseline"])
    rows = np.arange(len(X))
    for t in exported["trees"]:
        feature, threshold, left, right, value, leaf = (np.array(t[k]) for k in
                                                        ("feature", "threshold", "left", "right", "value", "leaf"))
        node = np.zeros(len(X), dtype=int)
        while not leaf[node].all():
            go_left = X[rows, feature[node]] <= threshold[node]
            node = np.where(leaf[node], node, np.where(go_left, left[node], right[node]))
        raw += value[node]
    return 1 / (1 + np.exp(-raw))


def check_export(exported: dict, model: HistGradientBoostingClassifier, X: np.ndarray) -> None:
    diff = np.abs(predict_exported(exported, X) - model.predict_proba(X)[:, 1]).max()
    print(f"export check: max |p_json - p_sklearn| = {diff:.2e} over {len(X)} rows")
    if diff > 1e-12:
        raise ValueError("exported trees disagree with scikit-learn")


def parity_fixture(df: pd.DataFrame, exported: dict, n_candles: int = 1000) -> dict:
    """Build expected outputs from the latest closed candles for the browser's parity test."""
    tail = df.iloc[-n_candles:].reset_index(drop=True)
    X, ids = features(tail)
    p = predict_exported(exported, X)
    confident = rolling_confident(np.abs(p - 0.5))
    return {
        "candles": [[int(r.open_time.timestamp() * 1000), r.open, r.high, r.low, r.close, r.volume]
                    for r in tail.itertuples()],
        "first_prediction_index": int(ids[0]),
        "last_features": X[-3:].tolist(),
        "p_up": p.tolist(),
        "confident": confident.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--walk-forward", action="store_true", help="Report yearly walk-forward results before the test period.")
    parser.add_argument("--export", action="store_true", help="Retrain on all data and export the model and a parity fixture as JSON.")
    parser.add_argument("--gate", action="store_true", help="Exit with an error, without exporting, if the model misses the release bar.")
    parser.add_argument("--summary", type=Path, help="Write a Markdown summary of the test to this file.")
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
    test_start = (pd.Timestamp(label_end[-1]) - pd.DateOffset(months=TEST_MONTHS)).normalize().to_datetime64()

    if args.walk_forward:
        for year in range(2020, 2025):
            tr = (label_end < np.datetime64(f"{year}-01-01")) & clear
            te = (start >= np.datetime64(f"{year}-01-01")) & (start < np.datetime64(f"{year + 1}-01-01"))
            te &= label_end < test_start
            p = build_model().fit(X[tr], up[tr]).predict_proba(X[te])[:, 1]
            m = evaluate(p, up[te], {h: x[te] for h, x in prev.items()}, vol[te], up[tr].mean())
            print(year, json.dumps({"all": m["all"]["model"]["acc"], "reversal_1": m["all"]["reversal_1"]["acc"],
                                    "confident": m["confident"]["model"]["acc"], "coverage": m["confident"]["coverage"],
                                    "reversal_1_biggest": m["confident"]["reversal_1_biggest_moves"]["acc"]}))
        return

    tr = (label_end < test_start) & clear
    te = start >= test_start
    model = build_model().fit(X[tr], up[tr])
    p = model.predict_proba(X[te])[:, 1]

    test_args = (p, up[te], {h: x[te] for h, x in prev.items()}, vol[te], up[tr].mean())
    recent_start = (pd.Timestamp(label_end[-1]) - pd.DateOffset(months=RECENT_MONTHS)).normalize().to_datetime64()
    years = pd.DatetimeIndex(start[te]).year.to_numpy()
    metrics = {"test": evaluate(*test_args), "recent": evaluate(*test_args, mask=start[te] >= recent_start)}
    for year in np.unique(years):
        metrics[str(year)] = evaluate(*test_args, mask=years == year)

    out = DATA / "models" / args.interval
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics_test.json").write_text(json.dumps(metrics, indent=2))
    print(f"train {tr.sum()}  test {te.sum()} ({pd.Timestamp(start[te][0])} → {pd.Timestamp(start[te][-1])})")
    period = f"{pd.Timestamp(start[te][0]).date()} to {pd.Timestamp(start[te][-1]).date()}"
    problems = check_gate(metrics["test"])
    report = summary(metrics["test"], metrics["recent"], args.interval, period, problems)
    print(report)
    if args.summary:
        args.summary.write_text(report)
    if args.gate and problems:
        sys.exit(1)

    if args.export:
        model = build_model().fit(X[clear], up[clear])
        exported = export_model(model, args.interval, metrics["test"], period, pd.Timestamp(label_end[clear][-1]))
        check_export(exported, model, X)
        (WEB / "public" / "models").mkdir(parents=True, exist_ok=True)
        (WEB / "public" / "models" / f"{args.interval}.json").write_text(json.dumps(exported, separators=(",", ":")))
        (WEB / "src" / f"predict.fixture.{args.interval}.json").write_text(
            json.dumps(parity_fixture(df, exported), separators=(",", ":")))
        print(f"exported model trained on {clear.sum()} samples through {exported['trained_through']}")


if __name__ == "__main__":
    main()
