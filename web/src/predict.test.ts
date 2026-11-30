import { describe, expect, it } from "vitest";
import model1h from "../public/models/1h.json";
import model30m from "../public/models/30m.json";
import model4h from "../public/models/4h.json";
import fixture1h from "./predict.fixture.1h.json";
import fixture30m from "./predict.fixture.30m.json";
import fixture4h from "./predict.fixture.4h.json";
import { explain } from "./explain";
import { type Candle, type Model, analyze, contributions, features, parseModel } from "./predict";

const cases = [
  { interval: "30m", model: model30m as unknown as Model, fixture: fixture30m },
  { interval: "1h", model: model1h as unknown as Model, fixture: fixture1h },
  { interval: "4h", model: model4h as unknown as Model, fixture: fixture4h },
];

describe("runtime input validation", () => {
  it("accepts a valid exported model and rejects invalid model metadata", () => {
    expect(parseModel(model1h, "1h").interval).toBe("1h");
    expect(() => parseModel({ ...model1h, interval: "4h" }, "1h")).toThrow("model file is invalid");
    expect(() => parseModel({ ...model1h, baseline: Number.NaN }, "1h")).toThrow("model file is invalid");
  });

  it("rejects a tree with a cycle", () => {
    const tree = model1h.trees[0];
    const malformed = {
      ...model1h,
      trees: [{ ...tree, left: [0, ...tree.left.slice(1)] }, ...model1h.trees.slice(1)],
    };
    expect(() => parseModel(malformed, "1h")).toThrow("model file is invalid");
  });

  it("rejects malformed candle data before computing features", () => {
    const m = parseModel(model1h, "1h");
    const candles: Candle[] = fixture1h.candles.slice(-140).map(([openTime, open, high, low, close, volume]) => ({
      openTime, open, high, low, close, volume,
    }));
    candles[0] = { ...candles[0], close: Number.NaN };
    expect(() => features(candles, m)).toThrow("Invalid candle");
  });
});

describe.each(cases)("parity with training/train.py ($interval)", ({ model: m, fixture }) => {
  // Rows with a feature on a split's edge may take the other branch on another machine; they only need to be close.
  const borderline = new Set<number>(fixture.borderline);
  const candles: Candle[] = fixture.candles.map(([openTime, open, high, low, close, volume]) => ({
    openTime, open, high, low, close, volume,
  }));

  it("computes the same features", () => {
    const { rows, ids } = features(candles, m);
    expect(ids[0]).toBe(fixture.first_prediction_index);
    rows.slice(-3).forEach((row, r) => {
      expect(row).toHaveLength(fixture.last_features[r].length);
      row.forEach((x, j) => expect(x).toBeCloseTo(fixture.last_features[r][j], 9));
    });
  });

  it("computes the same probabilities and confident flags", () => {
    const predictions = analyze(candles, m);
    expect(predictions).toHaveLength(fixture.p_up.length);
    predictions.forEach((p, k) => expect(p.pUp).toBeCloseTo(fixture.p_up[k], borderline.has(k) ? 1 : 9));
    const mismatched = predictions.filter((p, k) => p.confident !== fixture.confident[k]).length;
    expect(mismatched).toBeLessThanOrEqual(borderline.size);
  });

  it("explains every prediction exactly: the pushes add up to the model's score", () => {
    const { rows } = features(candles, m);
    rows.forEach((row, k) => {
      const { bias, byFeature } = contributions(row, m);
      const raw = bias + byFeature.reduce((a, b) => a + b, 0);
      expect(1 / (1 + Math.exp(-raw))).toBeCloseTo(fixture.p_up[k], borderline.has(k) ? 1 : 9);
    });
  });

  it("groups the latest prediction into plain-language reasons", () => {
    const reasons = explain(candles, m);
    expect(reasons).toHaveLength(7);
    reasons.forEach((r) => expect(r.text.length).toBeGreaterThan(5));
    expect(Math.abs(reasons[0].push)).toBeGreaterThanOrEqual(Math.abs(reasons[6].push));
  });
});
