import { describe, expect, it } from "vitest";
import model from "../public/models/1h.json";
import fixture from "./predict.fixture.1h.json";
import { type Candle, type Model, analyze, features } from "./predict";

const m = model as unknown as Model;
const candles: Candle[] = fixture.candles.map(([openTime, open, high, low, close, volume]) => ({
  openTime, open, high, low, close, volume,
}));

describe("parity with training/train.py", () => {
  it("computes the same features", () => {
    const { rows, ids } = features(candles, m);
    expect(ids[0]).toBe(fixture.first_prediction_index);
    rows.slice(-3).forEach((row, r) =>
      row.forEach((x, j) => expect(x).toBeCloseTo(fixture.last_features[r][j], 9)));
  });

  it("computes the same probabilities and confident flags", () => {
    const predictions = analyze(candles, m);
    expect(predictions).toHaveLength(fixture.p_up.length);
    predictions.forEach((p, k) => expect(p.pUp).toBeCloseTo(fixture.p_up[k], 9));
    expect(predictions.map((p) => p.confident)).toEqual(fixture.confident);
  });
});
