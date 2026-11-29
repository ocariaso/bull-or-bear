import type { Candle } from "./predict";

const HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"];
const MAX_LIMIT = 1000;

type RawKline = [number, string, string, string, string, string, number, ...unknown[]];

async function getKlines(host: string, symbol: string, interval: string, limit: number, endTime?: number): Promise<RawKline[]> {
  const params = new URLSearchParams({ symbol, interval, limit: String(limit) });
  if (endTime !== undefined) params.set("endTime", String(endTime));
  const res = await fetch(`${host}/api/v3/klines?${params}`);
  if (!res.ok) throw new Error(`${host} returned ${res.status}`);
  return res.json();
}

/** Fetch the latest `count` closed candles, dropping the one still forming. */
export async function fetchClosedCandles(symbol: string, interval: string, count: number): Promise<Candle[]> {
  for (const host of HOSTS) {
    try {
      let klines: RawKline[] = [];
      let endTime: number | undefined;
      while (klines.length <= count) {
        const batch = await getKlines(host, symbol, interval, Math.min(MAX_LIMIT, count + 1 - klines.length), endTime);
        if (batch.length === 0) break;
        klines = [...batch, ...klines];
        endTime = batch[0][0] - 1;
      }
      const now = Date.now();
      return klines
        .filter((k) => k[6] < now)
        .slice(-count)
        .map((k) => ({ openTime: k[0], open: +k[1], high: +k[2], low: +k[3], close: +k[4], volume: +k[5] }));
    } catch {
      continue;
    }
  }
  throw new Error("Couldn't reach Binance. It may be blocked in your region or temporarily down.");
}
