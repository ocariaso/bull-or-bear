import { type Candle, INTERVAL_MS, type Model, contributions, features } from "./predict";
import { day, hour, span as candleSpan } from "./time";

export type Reason = { key: string; text: string; push: number; from: number; to: number; label: string };

const pct = (x: number) => `${Math.abs(x * 100).toFixed(1)}%`;
const trendWord = (x: number) => (Math.abs(x) < 0.0005 ? "Flat" : `${x < 0 ? "Down" : "Up"} ${pct(x)}`);


/** Groups the model's input pushes for the latest candle into plain-language reasons, strongest first. */
export function explain(candles: Candle[], m: Model): Reason[] {
  const { rows, ids } = features(candles, m);
  const row = rows.at(-1);
  const i = ids.at(-1);
  if (!row || i === undefined) return [];
  const { byFeature } = contributions(row, m);
  const sum = (from: number, to: number) => byFeature.slice(from, to + 1).reduce((a, b) => a + b, 0);
  const c = candles.map((k) => k.close);
  const k = candles[i];
  const vol = row[m.lags + 4 * m.candle_lags];
  const move = (a: number, b: number) => c[b] / c[a] - 1;
  const step = INTERVAL_MS[m.interval];
  const open = (j: number) => candles[j].openTime;
  const callTime = open(i) + step;
  // Name times relative to the call: just the hour when it's within a day, otherwise the date too (or only the date for long spans).
  const at = (t: number) => (callTime - t < 86_400_000 ? hour(t) : `${day(t)} ${hour(t)}`);
  const between = (a: number, b: number) => (b - a >= 2 * 86_400_000 ? `from ${day(a)} to ${day(b)}` : `from ${at(a)} to ${at(b)}`);
  const lastCandle = `${candleSpan(open(i), open(i) + step)} ${m.interval === "1h" ? "hour" : "candle"}`;
  const shapeCandle = `${candleSpan(open(i), open(i) + step)} candle`;
  const shapes = 3 * m.candle_lags;

  const last = move(i - 1, i);
  const size = Math.abs(Math.log(1 + last)) / vol;
  const recent = move(i - 6, i - 1);
  const trend = move(i - 24, i - 6);
  const long = move(i - m.lags, i - 24);
  const body = Math.abs(k.close - k.open);
  const upperWick = k.high - Math.max(k.open, k.close);
  const lowerWick = Math.min(k.open, k.close) - k.low;
  const volRatio = k.volume / (candles.slice(i - m.vol_window + 1, i + 1).reduce((a, x) => a + x.volume, 0) / m.vol_window);

  const shapeText =
    lowerWick > 2 * upperWick && lowerWick > body
      ? `Long lower wick on the ${shapeCandle}`
      : upperWick > 2 * lowerWick && upperWick > body
        ? `Long upper wick on the ${shapeCandle}`
        : `${body / k.close > vol ? "Strong" : "Small"} ${k.close >= k.open ? "green" : "red"} ${shapeCandle}`;

  const reasons: Reason[] = [
    {
      key: "last",
      text: `BTC ${last < 0 ? "fell" : "rose"} ${pct(last)} in the ${lastCandle}${size > 1.5 ? ", a big move" : size < 0.5 ? ", a small move" : ""}`,
      push: sum(0, 0),
      from: i,
      to: i,
      label: `${last < 0 ? "−" : "+"}${pct(last)}`,
    },
    {
      key: "recent",
      text: `${trendWord(recent)} ${between(open(i - 5), open(i))}`,
      push: sum(1, 5),
      from: i - 5,
      to: i - 1,
      label: `${recent < 0 ? "−" : "+"}${pct(recent)}`,
    },
    {
      key: "trend",
      text: `${trendWord(trend)} ${between(open(i - 23), open(i - 5))}`,
      push: sum(6, 23),
      from: i - 23,
      to: i - 6,
      label: `${trend < 0 ? "−" : "+"}${pct(trend)}`,
    },
    {
      key: "long",
      text: `${trendWord(long)} ${between(open(i - m.lags + 1), open(i - 23))}`,
      push: sum(24, m.lags - 1),
      from: i - m.lags + 1,
      to: i - 24,
      label: `${long < 0 ? "−" : "+"}${pct(long)}`,
    },
    {
      key: "shapes",
      text: shapeText,
      push: sum(m.lags, m.lags + shapes - 1),
      from: i,
      to: i,
      label: "wick",
    },
    {
      key: "volume",
      text: volRatio >= 1 ? `Volume ${volRatio.toFixed(1)}× normal in the ${lastCandle}` : `Quiet volume (${volRatio.toFixed(1)}× normal) in the ${lastCandle}`,
      push: sum(m.lags + shapes, m.lags + shapes + m.candle_lags - 1),
      from: i,
      to: i,
      label: `vol ${volRatio.toFixed(1)}×`,
    },
    {
      key: "volatility",
      text: `Market ${vol * 100 < 0.5 ? "calm" : vol * 100 > 1 ? "choppy" : "moderately active"} lately (typical move ${pct(Math.exp(vol) - 1)})`,
      push: sum(m.lags + 4 * m.candle_lags, m.lags + 4 * m.candle_lags),
      from: i - m.vol_window + 1,
      to: i,
      label: "volatility",
    },
  ];
  return reasons.sort((a, b) => Math.abs(b.push) - Math.abs(a.push));
}
