import { INTERVAL_MS, type Candle } from "./predict";

const DAY_MS = 86_400_000;
const BASELINE_DAYS = 30;
const MIN_BASELINE_DAYS = 20;

export type MarketSnapshot = { change: number; range: number; volumeRatio: number | null; closes: number[] };

export function summarizeMarket(candles: Candle[], interval: string): MarketSnapshot | null {
  const step = INTERVAL_MS[interval];
  if (!step || DAY_MS % step !== 0) throw new Error(`Unsupported market interval: ${interval}`);
  const candlesPerDay = DAY_MS / step;
  if (candles.length < candlesPerDay) return null;

  const current = candles.slice(-candlesPerDay);
  if (current.some((c, i) => i > 0 && c.openTime - current[i - 1].openTime !== step)) return null;
  const high = Math.max(...current.map((c) => c.high));
  const low = Math.min(...current.map((c) => c.low));
  const currentVolume = current.reduce((sum, c) => sum + c.volume, 0);
  const dailyVolumes: number[] = [];

  for (let day = 1; day <= BASELINE_DAYS; day++) {
    const end = candles.length - candlesPerDay * day;
    const period = candles.slice(end - candlesPerDay, end);
    if (period.length === candlesPerDay && period.every((c, i) => i === 0 || c.openTime - period[i - 1].openTime === step)) {
      dailyVolumes.push(period.reduce((sum, c) => sum + c.volume, 0));
    }
  }

  const averageVolume = dailyVolumes.length >= MIN_BASELINE_DAYS
    ? dailyVolumes.reduce((sum, volume) => sum + volume, 0) / dailyVolumes.length
    : 0;
  const first = current[0];
  const last = current[current.length - 1];

  return {
    change: last.close / first.open - 1,
    range: high / low - 1,
    volumeRatio: averageVolume > 0 ? currentVolume / averageVolume : null,
    closes: current.map((c) => c.close),
  };
}

const signedPct = (value: number) => `${value > 0 ? "+" : ""}${(value * 100).toFixed(1)}%`;
const pct = (value: number) => `${(value * 100).toFixed(1)}%`;

export default function MarketPulse({ candles, interval }: { candles: Candle[]; interval: string }) {
  const market = summarizeMarket(candles, interval);
  if (!market) return null;
  const min = Math.min(...market.closes);
  const max = Math.max(...market.closes);
  const scale = max === min ? 1 : max - min;
  const steps = Math.max(market.closes.length - 1, 1);
  const points = market.closes
    .map((close, i) => `${(market.closes.length === 1 ? 50 : (i / steps) * 100)},${36 - ((close - min) / scale) * 32}`)
    .join(" ");

  return (
    <section className="market-pulse" aria-label="Market pulse">
      <div className="pulse-heading">
        <h3>Market pulse</h3>
        <span>Last 24h</span>
      </div>
      <svg className="pulse-chart" viewBox="0 0 100 40" preserveAspectRatio="none" role="img" aria-label="Bitcoin closing prices over the last 24 hours">
        {market.closes.length === 1 ? (
          <circle cx="50" cy="20" r="1.5" fill="currentColor" />
        ) : (
          <polyline points={points} fill="none" stroke="currentColor" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
        )}
      </svg>
      <dl className="pulse-stats">
        <div>
          <dt>Move</dt>
          <dd className={market.change >= 0 ? "bull-text" : "bear-text"}>{signedPct(market.change)}</dd>
        </div>
        <div>
          <dt>Range</dt>
          <dd>{pct(market.range)}</dd>
        </div>
        <div>
          <dt>Volume / 30d avg</dt>
          <dd>{market.volumeRatio === null ? "–" : `${market.volumeRatio.toFixed(1)}×`}</dd>
        </div>
      </dl>
      <p className="fine muted">Observed market context, not another prediction.</p>
    </section>
  );
}
