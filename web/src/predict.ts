export type Candle = { openTime: number; open: number; high: number; low: number; close: number; volume: number };

type Tree = { feature: number[]; threshold: number[]; left: number[]; right: number[]; value: number[]; leaf: boolean[]; count: number[] };

export type Model = {
  interval: string;
  horizon: number;
  lags: number;
  candle_lags: number;
  vol_window: number;
  confidence_window: number;
  confident_share: number;
  trained_through: string;
  tested: {
    period: string;
    coverage: number;
    confident_accuracy: number;
    confident_ci95: number;
    low_confidence_accuracy: number;
    low_confidence_ci95: number;
    baseline_accuracy: number;
  };
  baseline: number;
  trees: Tree[];
  /** Candle-size column for models trained on several candle sizes at once. */
  pool_index?: number;
};

export type Prediction = { index: number; openTime: number; pUp: number; confident: boolean; cutoff: number };

export const INTERVAL_MS: Record<string, number> = { "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000 };

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;
const isFiniteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const isPositiveInteger = (value: unknown): value is number => typeof value === "number" && Number.isInteger(value) && value > 0;
const isNonNegativeInteger = (value: unknown): value is number => typeof value === "number" && Number.isInteger(value) && value >= 0;
const isArray = (value: unknown): value is unknown[] => Array.isArray(value);

function isTree(value: unknown): value is Tree {
  if (!isRecord(value)) return false;
  const { feature, threshold, left, right, value: values, leaf, count } = value;
  if (!isArray(feature) || !isArray(threshold) || !isArray(left) || !isArray(right) ||
    !isArray(values) || !isArray(leaf) || !isArray(count)) return false;
  const size = feature.length;
  if (size === 0 || [threshold, left, right, values, leaf, count].some((array) => array.length !== size)) return false;
  if (!threshold.every(isFiniteNumber) || !values.every(isFiniteNumber) || !count.every((n: unknown) => isFiniteNumber(n) && n >= 0)) return false;
  if (!leaf.every((n: unknown) => typeof n === "boolean")) return false;
  if (!feature.every((n: unknown, i: number) => leaf[i] || isNonNegativeInteger(n)) ||
    !left.every((n: unknown, i: number) => leaf[i] || (isNonNegativeInteger(n) && n < size)) ||
    !right.every((n: unknown, i: number) => leaf[i] || (isNonNegativeInteger(n) && n < size))) return false;

  const visiting = new Set<number>();
  const visited = new Set<number>();
  const isAcyclic = (node: number): boolean => {
    if (leaf[node] || visited.has(node)) return true;
    if (visiting.has(node)) return false;
    visiting.add(node);
    const leftNode = left[node];
    const rightNode = right[node];
    const valid = isNonNegativeInteger(leftNode) && isNonNegativeInteger(rightNode) &&
      leftNode !== rightNode && isAcyclic(leftNode) && isAcyclic(rightNode);
    visiting.delete(node);
    visited.add(node);
    return valid;
  };
  return isAcyclic(0);
}

function isModel(value: unknown, interval: string): value is Model {
  if (!isRecord(value) || value.interval !== interval || !Object.hasOwn(INTERVAL_MS, interval)) return false;
  if (![value.horizon, value.lags, value.candle_lags, value.vol_window, value.confidence_window].every(isPositiveInteger)) return false;
  if (!isFiniteNumber(value.confident_share) || value.confident_share <= 0 || value.confident_share >= 1) return false;
  if (typeof value.trained_through !== "string" || !Number.isFinite(Date.parse(value.trained_through))) return false;
  if (!isFiniteNumber(value.baseline) || !isRecord(value.tested) || typeof value.tested.period !== "string") return false;
  const tested = value.tested;
  if (![tested.coverage, tested.confident_accuracy, tested.confident_ci95, tested.low_confidence_accuracy,
    tested.low_confidence_ci95, tested.baseline_accuracy].every((n) => isFiniteNumber(n) && n >= 0 && n <= 1)) return false;
  if (!Array.isArray(value.trees) || value.trees.length === 0 || !value.trees.every(isTree)) return false;
  return value.pool_index === undefined || isNonNegativeInteger(value.pool_index);
}

export function parseModel(value: unknown, interval: string): Model {
  if (!isModel(value, interval)) throw new Error(`The ${interval} model file is invalid.`);
  return value;
}

const mean = (w: number[]) => w.reduce((a, b) => a + b, 0) / w.length;

const std = (w: number[]) => {
  const m = mean(w);
  return Math.sqrt(w.reduce((a, x) => a + (x - m) ** 2, 0) / (w.length - 1));
};

function rolling(values: number[], window: number, fn: (w: number[]) => number): number[] {
  return values.map((_, i) => (i + 1 < window ? NaN : fn(values.slice(i + 1 - window, i + 1))));
}

/** Mirrors features() in training/train.py; the parity test keeps them in sync. */
export function features(candles: Candle[], m: Model): { rows: number[][]; ids: number[] } {
  const step = INTERVAL_MS[m.interval];
  if (!step) throw new Error(`Unsupported model interval: ${m.interval}`);
  for (const [i, k] of candles.entries()) {
    if (![k.openTime, k.open, k.high, k.low, k.close, k.volume].every(Number.isFinite) ||
      !Number.isSafeInteger(k.openTime) || Math.min(k.open, k.high, k.low, k.close) <= 0 || k.volume < 0 ||
      k.high < Math.max(k.open, k.close) || k.low > Math.min(k.open, k.close)) {
      throw new Error(`Invalid candle at index ${i}.`);
    }
  }
  const o = candles.map((k) => k.open);
  const h = candles.map((k) => k.high);
  const l = candles.map((k) => k.low);
  const c = candles.map((k) => k.close);
  const v = candles.map((k) => k.volume);

  const logRet = c.map((x, i) => (i === 0 ? 0 : Math.log(x / c[i - 1])));
  const volAll = rolling(logRet, m.vol_window, std);
  const volMean = rolling(v, m.vol_window, mean);
  const body = c.map((x, i) => (x - o[i]) / x);
  const upper = c.map((x, i) => (h[i] - Math.max(o[i], x)) / x);
  const lower = c.map((x, i) => (Math.min(o[i], x) - l[i]) / x);

  const segment: number[] = [];
  candles.forEach((k, i) => {
    const gap = i === 0 || k.openTime - candles[i - 1].openTime !== step;
    segment.push((i === 0 ? 0 : segment[i - 1]) + (gap ? 1 : 0));
  });

  const rows: number[][] = [];
  const ids: number[] = [];
  for (let i = m.lags; i < candles.length; i++) {
    if (segment[i - m.lags] !== segment[i]) continue;
    const vol = volAll[i];
    const row: number[] = [];
    for (let j = 0; j < m.lags; j++) row.push(logRet[i - j] / vol);
    for (const x of [body, upper, lower]) for (let j = 0; j < m.candle_lags; j++) row.push(x[i - j] / vol);
    for (let j = 0; j < m.candle_lags; j++) row.push(Math.log((v[i - j] + 1) / (volMean[i] + 1)));
    row.push(vol);
    if (m.pool_index !== undefined) row.push(m.pool_index);
    rows.push(row);
    ids.push(i);
  }
  return { rows, ids };
}

export function predictUp(row: number[], m: Model): number {
  let raw = m.baseline;
  for (const t of m.trees) {
    let node = 0;
    while (!t.leaf[node]) node = row[t.feature[node]] <= t.threshold[node] ? t.left[node] : t.right[node];
    raw += t.value[node];
  }
  return 1 / (1 + Math.exp(-raw));
}

/** Returns the score needed to be in the top share of the previous window, using pandas' linear-interpolation quantile. */
export function cutoffs(scores: number[], window: number, share: number): number[] {
  const pos = (window - 1) * (1 - share);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return scores.map((_, k) => {
    if (k < window) return NaN;
    const w = scores.slice(k - window, k).sort((a, b) => a - b);
    return w[lo] + (w[hi] - w[lo]) * (pos - lo);
  });
}

export function analyze(candles: Candle[], m: Model): Prediction[] {
  const { rows, ids } = features(candles, m);
  const pUp = rows.map((r) => predictUp(r, m));
  const scores = pUp.map((p) => Math.abs(p - 0.5));
  const cut = cutoffs(scores, m.confidence_window, m.confident_share);
  return ids.map((index, k) => ({ index, openTime: candles[index].openTime, pUp: pUp[k], confident: scores[k] >= cut[k], cutoff: cut[k] }));
}

const expectations = new WeakMap<Tree, number[]>();

/** Average leaf value reachable from each node, weighted by how many training rows reached it. */
function nodeExpectations(t: Tree): number[] {
  let e = expectations.get(t);
  if (e) return e;
  const out = new Array<number>(t.value.length);
  const walk = (n: number): number => {
    if (t.leaf[n]) return (out[n] = t.value[n]);
    const [l, r] = [walk(t.left[n]), walk(t.right[n])];
    const [cl, cr] = [t.count[t.left[n]], t.count[t.right[n]]];
    return (out[n] = (cl * l + cr * r) / (cl + cr));
  };
  walk(0);
  expectations.set(t, (e = out));
  return e;
}

/** Splits one prediction's raw score into a starting value plus a push from every input; they add up exactly. */
export function contributions(row: number[], m: Model): { bias: number; byFeature: number[] } {
  const byFeature = new Array<number>(row.length).fill(0);
  let bias = m.baseline;
  for (const t of m.trees) {
    const e = nodeExpectations(t);
    let node = 0;
    bias += e[0];
    while (!t.leaf[node]) {
      const next = row[t.feature[node]] <= t.threshold[node] ? t.left[node] : t.right[node];
      byFeature[t.feature[node]] += e[next] - e[node];
      node = next;
    }
  }
  return { bias, byFeature };
}
