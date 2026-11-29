import argparse
import multiprocessing as mp
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

DATA = Path(__file__).resolve().parent.parent / "data"
SEED = 42
IMAGE_SIZE = 224
MIN_CANDLES, MAX_CANDLES = 30, 120
VOL_WINDOW = 100
HORIZONS = (1, 4)
LOOKBACK = max(MAX_CANDLES, VOL_WINDOW)
SPLITS = [("train", "2024-01-01"), ("val", "2025-01-01"), ("test", None)]
MA_PERIODS = (7, 20, 25, 50, 99, 200)

DARK_BGS = ["#131722", "#0b0e11", "#161a25", "#1e222d", "#000000", "#181a20"]
LIGHT_BGS = ["#ffffff", "#fafafa", "#f5f5f5", "#fdfdfd"]
COLOR_SCHEMES = [("#26a69a", "#ef5350"), ("#0ecb81", "#f6465d"), ("#089981", "#f23645"),
                 ("#22ab94", "#f7525f"), ("#4caf50", "#f44336"), ("#00b746", "#ef403c")]
MA_COLORS = ["#f0b90b", "#e040fb", "#2196f3", "#ff9800", "#7e57c2", "#00bcd4", "#ffeb3b"]

S: dict = {}


def load(interval: str) -> pd.DataFrame:
    """Load candles into module state and return one row per valid sample with its labels."""
    df = pd.read_parquet(DATA / f"btcusdt_{interval}.parquet")
    close = df["close"].to_numpy()
    S.update(
        time=df["open_time"], o=df["open"].to_numpy(), h=df["high"].to_numpy(),
        l=df["low"].to_numpy(), c=close, v=df["volume"].to_numpy(),
        ma={p: df["close"].rolling(p).mean().to_numpy() for p in MA_PERIODS},
    )

    segment = (df["open_time"].diff() != pd.Timedelta(interval)).cumsum().to_numpy()
    split = np.full(len(df), "", dtype=object)
    start = None
    for name, end in SPLITS:
        mask = np.ones(len(df), dtype=bool)
        if start:
            mask &= df["open_time"] >= pd.Timestamp(start, tz="UTC")
        if end:
            mask &= df["open_time"] < pd.Timestamp(end, tz="UTC")
        split[mask] = name
        start = end

    i = np.arange(LOOKBACK, len(df) - max(HORIZONS))
    first, last = i - LOOKBACK, i + max(HORIZONS)
    i = i[(segment[first] == segment[last]) & (split[first] == split[last])]

    log_ret = np.log(df["close"]).diff()
    samples = pd.DataFrame({
        "id": i,
        "open_time": df["open_time"].to_numpy()[i],
        "split": split[i],
        **{f"ret_{h}": close[i + h] / close[i] - 1 for h in HORIZONS},
        "vol": log_ret.rolling(VOL_WINDOW).std().to_numpy()[i],
    })
    return samples


def render(fig: plt.Figure, i: int, rng: np.random.Generator) -> tuple[Image.Image, int]:
    """Draw the candles ending at row i in a random style and return a square image."""
    n = int(rng.integers(MIN_CANDLES, MAX_CANDLES + 1))
    win = slice(i - n + 1, i + 1)
    scale = 10 ** rng.uniform(2, 5.3) / S["c"][i]
    o, h, l, c = (S[k][win] * scale for k in "ohlc")
    v = S["v"][win]
    x = np.arange(n)
    rising = c >= o

    dark = rng.random() < 0.6
    bg = rng.choice(DARK_BGS if dark else LIGHT_BGS)
    fg = "#b2b5be" if dark else "#434651"
    grid = "#2a2e39" if dark else "#e0e3eb"
    if rng.random() < 0.12:
        up, down = ("#d1d4dc", "#5d606b") if dark else ("#ffffff", "#000000")
        edge_up = edge_down = fg if not dark else None
    else:
        up, down = COLOR_SCHEMES[rng.integers(len(COLOR_SCHEMES))]
        edge_up, edge_down = up, down
    hollow = rng.random() < 0.15

    fig.clear()
    fig.set_size_inches(rng.integers(300, 900) / 100, rng.integers(250, 700) / 100)
    fig.set_facecolor(bg)
    show_volume = rng.random() < 0.4
    if show_volume:
        ax, vax = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [rng.uniform(3, 6), 1], "hspace": 0})
    else:
        ax, vax = fig.subplots(), None

    price_axis = rng.choice(["right", "left", "none"], p=[0.5, 0.2, 0.3])
    fig.subplots_adjust(
        left=0.1 if price_axis == "left" else rng.uniform(0.01, 0.04),
        right=0.88 if price_axis == "right" else rng.uniform(0.96, 0.99),
        top=rng.uniform(0.94, 0.99), bottom=rng.uniform(0.06, 0.12),
    )
    font = rng.uniform(6, 10)
    for a in [ax, vax] if vax else [ax]:
        a.set_facecolor(bg)
        for spine in a.spines.values():
            spine.set_color(grid)
            spine.set_visible(rng.random() < 0.5)
        a.tick_params(colors=fg, labelsize=font, length=0)
        if rng.random() < 0.5:
            a.grid(color=grid, linewidth=0.6)
        a.set_axisbelow(True)

    if price_axis == "right":
        ax.yaxis.tick_right()
    elif price_axis == "none":
        ax.tick_params(labelleft=False, labelright=False)

    colors = np.where(rising, up, down)
    edges = np.where(rising, edge_up or up, edge_down or down)
    faces = np.where(rising & hollow, bg, colors)
    ax.vlines(x, l, h, colors=colors, linewidth=rng.uniform(0.6, 1.4), zorder=2)
    body = np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.002)
    ax.bar(x, body, rng.uniform(0.5, 0.85), np.minimum(o, c), color=faces, edgecolor=edges,
           linewidth=0.7, zorder=3)

    for p in rng.choice(MA_PERIODS, size=rng.integers(0, 4), replace=False):
        ax.plot(x, S["ma"][p][win] * scale, color=rng.choice(MA_COLORS), linewidth=rng.uniform(0.8, 1.6), zorder=4)
    if rng.random() < 0.3:
        ax.axhline(c[-1], color=colors[-1], linestyle=rng.choice(["--", ":"]), linewidth=0.8, zorder=1)

    pad = (h.max() - l.min()) * rng.uniform(0.02, 0.15, size=2)
    ax.set_ylim(l.min() - pad[0], h.max() + pad[1])
    right_pad = rng.uniform(0, 15) if rng.random() < 0.5 else 0
    ax.set_xlim(-0.5 - rng.uniform(0, 1), n - 0.5 + right_pad)

    if vax is not None:
        vax.bar(x, v, 0.7, color=colors, alpha=0.5)
        vax.set_ylim(0, v.max() * rng.uniform(1.1, 2.5))
        vax.tick_params(labelleft=False, labelright=False)
    bottom = vax if vax is not None else ax
    if rng.random() < 0.5:
        ticks = x[:: max(1, n // 5)]
        bottom.set_xticks(ticks, S["time"].iloc[i - n + 1 + ticks].dt.strftime("%H:%M"))
    else:
        bottom.tick_params(labelbottom=False)
    if vax is not None:
        ax.tick_params(labelbottom=False)

    fig.canvas.draw()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS), n


def _work(args: tuple[int, Path]) -> tuple[int, int]:
    i, out = args
    if "fig" not in S:
        S["fig"] = plt.figure(dpi=100)
    rng = np.random.default_rng([SEED, i])
    img, n = render(S["fig"], i, rng)
    img.save(out / f"{i:06d}.jpg", quality=int(rng.integers(70, 96)))
    return i, n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    samples = load(args.interval)
    out = DATA / "charts" / args.interval
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    counts = {}
    with mp.get_context("fork").Pool(args.workers) as pool:
        tasks = [(i, out) for i in samples["id"]]
        for done, (i, n) in enumerate(pool.imap_unordered(_work, tasks, chunksize=64), 1):
            counts[i] = n
            if done % 5000 == 0:
                print(f"{done}/{len(tasks)}", flush=True)

    samples["n_candles"] = samples["id"].map(counts)
    samples.to_parquet(out / "labels.parquet", index=False)
    print(samples.groupby("split").agg(n=("id", "size"), start=("open_time", "min"), end=("open_time", "max")))


if __name__ == "__main__":
    main()
