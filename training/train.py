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
CONFIDENCE_DAYS = 30
TEST_MONTHS = 36
HISTORY_DAYS = 365
RECENT_MONTHS = 12
GATE_COVERAGE = (0.07, 0.13)
# 30m and 4h also learn from 1h candles with a smaller model, which tested better than training alone.
TRAINING = {
    "30m": {"pool": ["30m", "1h"], "simple": True},
    "1h": {"pool": None, "simple": False},
    "4h": {"pool": ["1h", "4h"], "simple": True},
}


def confidence_window(interval: str) -> int:
    return int(pd.Timedelta(days=CONFIDENCE_DAYS) / pd.Timedelta(interval))


def features(df: pd.DataFrame, interval: str) -> tuple[np.ndarray, np.ndarray]:
    """Return feature rows for every candle with enough contiguous history, and their row indices."""
    o, h, l, c, v = (df[k].to_numpy() for k in ["open", "high", "low", "close", "volume"])
    log_ret = np.concatenate([[0.0], np.log(c[1:] / c[:-1])])
    vol_all = pd.Series(log_ret).rolling(VOL_WINDOW).std().to_numpy()
    vol_mean = pd.Series(v).rolling(VOL_WINDOW).mean().to_numpy()
    segment = (df["open_time"].diff() != pd.Timedelta(interval)).cumsum().to_numpy()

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


def build_model(simple: bool = False) -> HistGradientBoostingClassifier:
    if simple:
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=50,
                                              l2_regularization=2.0, early_stopping=False, random_state=0)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_leaf_nodes=15,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def rolling_cutoff(score: np.ndarray, window: int) -> np.ndarray:
    """Return the score needed to be in the top share of the previous window, using only past values."""
    return pd.Series(score).shift(1).rolling(window).quantile(1 - CONFIDENT_SHARE).to_numpy()


def rolling_confident(score: np.ndarray, window: int) -> np.ndarray:
    return score >= rolling_cutoff(score, window)


def accuracy(pred_up: np.ndarray, up: np.ndarray) -> dict:
    if len(up) == 0:
        return {"acc": None, "ci95": None, "n": 0}
    acc = float((pred_up == up).mean())
    return {"acc": round(acc, 4), "ci95": round(1.96 * np.sqrt(acc * (1 - acc) / len(up)), 4), "n": int(len(up))}


def evaluate(p_up: np.ndarray, up: np.ndarray, prev: dict, vol: np.ndarray, train_up_rate: float, window: int,
             mask: np.ndarray | None = None) -> dict:
    """Score the model and baselines, optionally on a slice whose confidence cutoffs come from the full history."""
    score = np.abs(p_up - 0.5)
    cutoff = rolling_cutoff(score, window)
    confident, low = score >= cutoff, score < cutoff
    rev_confident = {h: rolling_confident(np.abs(prev[h]) / vol, window) for h in prev}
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
        f"| High confidence ({conf['coverage']:.1%} of candles) | {conf['model']['acc']:.1%} ± {conf['model']['ci95']:.1%} | {rule:.1%} |",
        f"| Low confidence | {low['model']['acc']:.1%} ± {low['model']['ci95']:.1%} | |",
        f"| All candles | {everything['model']['acc']:.1%} ± {everything['model']['ci95']:.1%} | {best:.1%} |",
        f"| Early warning: high confidence, last {RECENT_MONTHS} months | {recent_acc['acc']:.1%} ± {recent_acc['ci95']:.1%} | {recent_rule:.1%} |",
    ]
    return "\n".join(rows + ([""] + [f"- {p}" for p in problems] if problems else [])) + "\n"


def tested_block(m: dict, period: str) -> dict:
    """The test results the app shows for a model."""
    return {
        "period": period,
        "coverage": m["confident"]["coverage"],
        "confident_accuracy": m["confident"]["model"]["acc"],
        "confident_ci95": m["confident"]["model"]["ci95"],
        "low_confidence_accuracy": m["low_confidence"]["model"]["acc"],
        "low_confidence_ci95": m["low_confidence"]["model"]["ci95"],
        "baseline_accuracy": max(v["acc"] for k, v in m["confident"].items() if k.startswith("reversal")),
    }


def older_than_live(interval: str, trained_through: pd.Timestamp) -> str | None:
    """Explain why this data ends before the live model's, which means recent candles are missing."""
    path = WEB / "public" / "models" / f"{interval}.json"
    if not path.exists():
        return None
    live = pd.Timestamp(json.loads(path.read_text())["trained_through"].removesuffix("Z"))
    if trained_through >= live:
        return None
    return (f"## {interval} model check: FAIL\nThe data ends {trained_through}, before the live model's {live}: "
            "recent candles are missing from the download, so the live model stays.\n")


def record_history(interval: str, data_through: pd.Timestamp, tested: dict, problems: list[str]) -> None:
    """Add this release check to the model history the app shows, one entry per data day."""
    path = WEB / "public" / "models" / "history.json"
    history = json.loads(path.read_text()) if path.exists() else {}
    day = str(data_through.date())
    entries = [e for e in history.get(interval, []) if e["data_through"] != day]
    entries.append({"data_through": day, "passed": not problems, "problems": problems} | tested)
    history[interval] = sorted(entries, key=lambda e: e["data_through"])[-HISTORY_DAYS:]
    path.write_text(json.dumps(history, indent=1) + "\n")


def export_model(model: HistGradientBoostingClassifier, interval: str, tested: dict, period: str, trained_through: pd.Timestamp,
                 pool_index: int | None = None) -> dict:
    """Convert the fitted trees and the settings the browser needs into plain JSON."""
    trees = []
    for (tree,) in model._predictors:
        n = tree.nodes
        trees.append({k: n[f].tolist() for k, f in [("feature", "feature_idx"), ("threshold", "num_threshold"),
                                                     ("left", "left"), ("right", "right"), ("value", "value"), ("count", "count")]}
                     | {"leaf": n["is_leaf"].astype(bool).tolist()})
    return {
        "interval": interval,
        "horizon": HORIZON,
        "lags": LAGS,
        "candle_lags": CANDLE_LAGS,
        "vol_window": VOL_WINDOW,
        "confidence_window": confidence_window(interval),
        "confident_share": CONFIDENT_SHARE,
        "trained_through": trained_through.isoformat() + "Z",
        "tested": tested_block(tested, period),
        "baseline": float(model._baseline_prediction.ravel()[0]),
        "trees": trees,
    } | ({"pool_index": pool_index} if pool_index is not None else {})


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


def borderline_rows(exported: dict, X: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
    """Rows where a feature sits so close to a split that last-digit differences between machines can flip the branch."""
    rows = np.arange(len(X))
    near = np.zeros(len(X), dtype=bool)
    for t in exported["trees"]:
        feature, threshold, left, right, leaf = (np.array(t[k]) for k in ("feature", "threshold", "left", "right", "leaf"))
        node = np.zeros(len(X), dtype=int)
        while not leaf[node].all():
            x, th = X[rows, feature[node]], threshold[node]
            near |= ~leaf[node] & (x != th) & (np.abs(x - th) <= tolerance * np.maximum(np.abs(th), 1e-12))
            node = np.where(leaf[node], node, np.where(x <= th, left[node], right[node]))
    return np.flatnonzero(near)


def check_export(exported: dict, model: HistGradientBoostingClassifier, X: np.ndarray) -> None:
    diff = np.abs(predict_exported(exported, X) - model.predict_proba(X)[:, 1]).max()
    print(f"export check: max |p_json - p_sklearn| = {diff:.2e} over {len(X)} rows")
    if diff > 1e-12:
        raise ValueError("exported trees disagree with scikit-learn")


def with_pool(X: np.ndarray, pool_index: int | None) -> np.ndarray:
    """Append the candle-size column that pooled models use to tell their training sources apart."""
    return X if pool_index is None else np.column_stack([X, np.full(len(X), pool_index)])


def parity_fixture(df: pd.DataFrame, exported: dict) -> dict:
    """Build expected outputs from the latest closed candles for the browser's parity test."""
    window = exported["confidence_window"]
    tail = df.iloc[-max(1000, LAGS + window + 160):].reset_index(drop=True)
    X, ids = features(tail, exported["interval"])
    X = with_pool(X, exported.get("pool_index"))
    p = predict_exported(exported, X)
    confident = rolling_confident(np.abs(p - 0.5), window)
    return {
        "candles": [[int(r.open_time.timestamp() * 1000), r.open, r.high, r.low, r.close, r.volume]
                    for r in tail.itertuples()],
        "first_prediction_index": int(ids[0]),
        "last_features": X[-3:].tolist(),
        "p_up": p.tolist(),
        "confident": confident.tolist(),
        "borderline": borderline_rows(exported, X).tolist(),
    }


def prepare(interval: str) -> dict:
    """Load one candle size and return its feature rows, labels and timing."""
    df = pd.read_parquet(DATA / f"btcusdt_{interval}.parquet")
    X, ids = features(df, interval)
    ids, X = ids[ids + HORIZON < len(df)], X[ids + HORIZON < len(df)]
    c = df["close"].to_numpy()
    segment = (df["open_time"].diff() != pd.Timedelta(interval)).cumsum().to_numpy()
    keep = segment[ids] == segment[ids + HORIZON]
    X, ids = X[keep], ids[keep]
    ret = c[ids + HORIZON] / c[ids] - 1
    vol = X[:, -1]
    times = df["open_time"].dt.tz_localize(None).to_numpy()
    return {
        "df": df, "X": X, "up": (ret > 0).astype(int), "ret": ret, "vol": vol,
        "prev": {1: np.log(c[ids] / c[ids - 1]), 4: np.log(c[ids] / c[ids - 4])},
        "start": times[ids], "label_end": times[ids + HORIZON],
        "clear": np.abs(ret) >= K * vol * np.sqrt(HORIZON),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", default="1h", choices=list(TRAINING))
    parser.add_argument("--walk-forward", action="store_true", help="Report yearly walk-forward results before the test period.")
    parser.add_argument("--export", action="store_true", help="Retrain on all data and export the model and a parity fixture as JSON.")
    parser.add_argument("--gate", action="store_true", help="Exit with an error, without exporting, if the model misses the release bar.")
    parser.add_argument("--record", action="store_true", help="Add this gate check to the app's model history (the nightly job does this).")
    parser.add_argument("--summary", type=Path, help="Write a Markdown summary of the test to this file.")
    args = parser.parse_args()

    cfg = TRAINING[args.interval]
    pool = cfg["pool"] or [args.interval]
    pool_index = pool.index(args.interval) if cfg["pool"] else None
    data = {iv: prepare(iv) for iv in pool}
    d = data[args.interval]
    window = confidence_window(args.interval)
    target_X = with_pool(d["X"], pool_index)

    def training_rows(before: np.datetime64 | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Clear-move rows from every pooled candle size whose label ends before the cutoff."""
        Xs, ys = [], []
        for k, iv in enumerate(pool):
            b = data[iv]
            m = b["clear"] if before is None else b["clear"] & (b["label_end"] < before)
            Xs.append(with_pool(b["X"][m], k if cfg["pool"] else None))
            ys.append(b["up"][m])
        return np.vstack(Xs), np.concatenate(ys)

    up, start, label_end, vol, prev = d["up"], d["start"], d["label_end"], d["vol"], d["prev"]
    trained_through = pd.Timestamp(label_end[d["clear"]][-1])
    stale = older_than_live(args.interval, trained_through) if args.gate else None
    if stale:
        print(stale)
        if args.summary:
            args.summary.write_text(stale)
        sys.exit(1)
    test_start = (pd.Timestamp(label_end[-1]) - pd.DateOffset(months=TEST_MONTHS)).normalize().to_datetime64()

    if args.walk_forward:
        for year in range(2020, pd.Timestamp(test_start).year + 1):
            Xt, yt = training_rows(np.datetime64(f"{year}-01-01"))
            te = (start >= np.datetime64(f"{year}-01-01")) & (start < np.datetime64(f"{year + 1}-01-01"))
            te &= label_end < test_start
            p = build_model(cfg["simple"]).fit(Xt, yt).predict_proba(target_X[te])[:, 1]
            m = evaluate(p, up[te], {h: x[te] for h, x in prev.items()}, vol[te], yt.mean(), window)
            print(year, json.dumps({"all": m["all"]["model"]["acc"], "reversal_1": m["all"]["reversal_1"]["acc"],
                                    "confident": m["confident"]["model"]["acc"], "coverage": m["confident"]["coverage"],
                                    "reversal_1_biggest": m["confident"]["reversal_1_biggest_moves"]["acc"]}))
        return

    Xt, yt = training_rows(test_start)
    te = start >= test_start
    model = build_model(cfg["simple"]).fit(Xt, yt)
    p = model.predict_proba(target_X[te])[:, 1]

    test_args = (p, up[te], {h: x[te] for h, x in prev.items()}, vol[te], yt.mean(), window)
    recent_start = (pd.Timestamp(label_end[-1]) - pd.DateOffset(months=RECENT_MONTHS)).normalize().to_datetime64()
    years = pd.DatetimeIndex(start[te]).year.to_numpy()
    metrics = {"test": evaluate(*test_args), "recent": evaluate(*test_args, mask=start[te] >= recent_start)}
    for year in np.unique(years):
        metrics[str(year)] = evaluate(*test_args, mask=years == year)

    out = DATA / "models" / args.interval
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics_test.json").write_text(json.dumps(metrics, indent=2))
    print(f"train {len(yt)}  test {te.sum()} ({pd.Timestamp(start[te][0])} → {pd.Timestamp(start[te][-1])})")
    period = f"{pd.Timestamp(start[te][0]).date()} to {pd.Timestamp(start[te][-1]).date()}"
    problems = check_gate(metrics["test"])
    report = summary(metrics["test"], metrics["recent"], args.interval, period, problems)
    print(report)
    if args.summary:
        args.summary.write_text(report)
    def record() -> None:
        if args.record:
            record_history(args.interval, pd.Timestamp(label_end[-1]), tested_block(metrics["test"], period), problems)

    if args.gate and problems:
        record()
        sys.exit(1)

    if args.export:
        Xa, ya = training_rows()
        model = build_model(cfg["simple"]).fit(Xa, ya)
        exported = export_model(model, args.interval, metrics["test"], period, trained_through, pool_index)
        check_export(exported, model, target_X)
        (WEB / "public" / "models").mkdir(parents=True, exist_ok=True)
        (WEB / "public" / "models" / f"{args.interval}.json").write_text(json.dumps(exported, separators=(",", ":")))
        (WEB / "src" / f"predict.fixture.{args.interval}.json").write_text(
            json.dumps(parity_fixture(d["df"], exported), separators=(",", ":")))
        print(f"exported model trained on {len(ya)} samples through {exported['trained_through']}")
    # A pass is recorded only once the export has worked, so history never shows a model that didn't go live.
    if args.gate:
        record()


if __name__ == "__main__":
    main()
