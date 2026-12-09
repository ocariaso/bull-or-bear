import argparse
import hashlib
import io
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://data.binance.vision/data/spot"
DATA = Path(__file__).resolve().parent.parent / "data"
LATE_DAYS = 3

# Retry brief network errors and server hiccups so one bad response doesn't fail a whole run.
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])))

COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
           "quote_volume", "num_trades", "taker_base", "taker_quote", "ignore"]


def archive_urls(symbol: str, interval: str, start: date, today: date) -> list[tuple[str | None, list[str]]]:
    """One entry per month: its monthly file (none for the current month) and its daily files as a fallback."""
    def daily(first: date, end: date) -> list[str]:
        days = [first + timedelta(days=i) for i in range((end - first).days)]
        return [f"{BASE}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{d:%Y-%m-%d}.zip" for d in days]

    months = []
    month = start.replace(day=1)
    this_month = today.replace(day=1)
    while month < this_month:
        following = (month + timedelta(days=32)).replace(day=1)
        months.append((f"{BASE}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month:%Y-%m}.zip", daily(month, following)))
        month = following
    months.append((None, daily(this_month, today)))
    return months


def fetch(url: str, dest: Path) -> bool:
    """Download a zip and verify its SHA256, returning False if Binance hasn't published it yet."""
    if dest.exists():
        return True
    resp = session.get(url, timeout=60)
    if resp.status_code == 404:
        return False
    resp.raise_for_status()
    checksum = session.get(url + ".CHECKSUM", timeout=60)
    checksum.raise_for_status()
    parts = checksum.text.split()
    if not parts:
        raise ValueError(f"empty checksum: {url}")
    expected = parts[0]
    if hashlib.sha256(resp.content).hexdigest() != expected:
        raise ValueError(f"checksum mismatch: {url}")
    # Write then rename, so an interrupted run never leaves a half-written zip that later runs would trust.
    part = dest.with_suffix(".part")
    part.write_bytes(resp.content)
    part.replace(dest)
    return True


def read_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, names=COLUMNS, dtype=str)
    return df[df["open_time"].str.isdigit()]


def clean(frames: list[pd.DataFrame], interval: str) -> pd.DataFrame:
    if not frames:
        raise ValueError("no candle archive data was downloaded")
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise ValueError("candle archives contain no rows")
    ts = df["open_time"].astype("int64")
    # Binance switched spot timestamps from ms to µs in 2025.
    ts = ts.where(ts < 10**14, ts // 1000)
    df = pd.DataFrame({
        "open_time": pd.to_datetime(ts, unit="ms", utc=True),
        **{c: df[c].astype("float64") for c in ["open", "high", "low", "close", "volume"]},
        "num_trades": df["num_trades"].astype("int64"),
    })
    values = df[["open", "high", "low", "close", "volume"]]
    if values.isna().any().any() or values.isin([float("inf"), -float("inf")]).any().any():
        raise ValueError("candles contain non-finite numeric values")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("candles contain non-positive prices")
    if (df["volume"] < 0).any() or (df["num_trades"] < 0).any():
        raise ValueError("candles contain negative volume or trade counts")
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)

    bad = (df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1))
    if bad.any():
        raise ValueError(f"{bad.sum()} candles with inconsistent OHLC")

    # Binance's Feb 2018 outage left candles off the time grid; drop them and treat as a gap.
    off_grid = df["open_time"] != df["open_time"].dt.floor(pd.Timedelta(interval))
    if off_grid.any():
        print(f"dropped {off_grid.sum()} off-grid candles")
    df = df[~off_grid].reset_index(drop=True)
    if df.empty:
        raise ValueError("no valid on-grid candles remain")
    return df


def report_gaps(df: pd.DataFrame, interval: str) -> None:
    step = pd.Timedelta(interval)
    diff = df["open_time"].diff()
    gaps = df[diff > step]
    missing = int(((diff[diff > step] / step) - 1).sum())
    print(f"{len(gaps)} gaps, {missing} missing candles")
    for t, d in zip(gaps["open_time"], diff[gaps.index]):
        print(f"  {t - d + step:%Y-%m-%d %H:%M} → {t:%Y-%m-%d %H:%M}  ({int(d / step) - 1} missing)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--start", default="2017-08-01", type=date.fromisoformat)
    args = parser.parse_args()

    raw_dir = DATA / "raw" / args.interval
    raw_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    today = datetime.now(timezone.utc).date()
    for monthly, daily in archive_urls(args.symbol, args.interval, args.start, today):
        if monthly:
            dest = raw_dir / monthly.rsplit("/", 1)[1]
            if fetch(monthly, dest):
                frames.append(read_zip(dest))
                continue
            # Binance publishes a month's file a few days after it ends; until then its daily files fill in.
            print(f"not published yet: {dest.name}, using daily files")
        for url in daily:
            dest = raw_dir / url.rsplit("/", 1)[1]
            if fetch(url, dest):
                frames.append(read_zip(dest))
            elif date.fromisoformat(dest.stem[-10:]) < today - timedelta(days=LATE_DAYS):
                raise ValueError(f"{dest.name} is still missing after {LATE_DAYS} days; refusing to train with a gap")
            else:
                print(f"not published yet: {dest.name}")

    df = clean(frames, args.interval)
    out = DATA / f"{args.symbol.lower()}_{args.interval}.parquet"
    df.to_parquet(out, index=False)

    print(f"{len(df)} candles, {df['open_time'].iloc[0]} → {df['open_time'].iloc[-1]}")
    report_gaps(df, args.interval)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
