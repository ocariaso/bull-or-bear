import type { Candle } from "./predict";

const HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"];
const MAX_LIMIT = 1000;
const REQUEST_TIMEOUT_MS = 15_000;

type RawKline = [number, string, string, string, string, string, number, ...unknown[]];

async function getKlines(host: string, symbol: string, interval: string, limit: number, signal: AbortSignal, endTime?: number): Promise<RawKline[]> {
  const params = new URLSearchParams({ symbol, interval, limit: String(limit) });
  if (endTime !== undefined) params.set("endTime", String(endTime));
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  const abort = () => controller.abort(signal.reason);
  signal.addEventListener("abort", abort, { once: true });
  if (signal.aborted) abort();
  try {
    const res = await fetch(`${host}/api/v3/klines?${params}`, { signal: controller.signal });
    if (!res.ok) throw new Error(`${host} returned ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(timeout);
    signal.removeEventListener("abort", abort);
  }
}

/** Fetch the latest `count` closed candles, dropping the one still forming. */
export async function fetchClosedCandles(symbol: string, interval: string, count: number, signal: AbortSignal): Promise<Candle[]> {
  for (const host of HOSTS) {
    try {
      let klines: RawKline[] = [];
      let endTime: number | undefined;
      while (klines.length <= count) {
        const batch = await getKlines(host, symbol, interval, Math.min(MAX_LIMIT, count + 1 - klines.length), signal, endTime);
        if (batch.length === 0) break;
        klines = [...batch, ...klines];
        endTime = batch[0][0] - 1;
      }
      // Binance always lists the still-forming candle last; dropping it avoids trusting the visitor's clock.
      return klines
        .slice(0, -1)
        .slice(-count)
        .map((k) => ({ openTime: k[0], open: +k[1], high: +k[2], low: +k[3], close: +k[4], volume: +k[5] }));
    } catch (error) {
      if (signal.aborted) throw error;
      continue;
    }
  }
  throw new Error("Couldn't reach Binance. It may be blocked in your region or temporarily down.");
}
