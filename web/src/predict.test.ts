import { describe, expect, it } from "vitest";
import model1h from "../public/models/1h.json";
import model4h from "../public/models/4h.json";
import fixture1h from "./predict.fixture.1h.json";
import fixture4h from "./predict.fixture.4h.json";
import { type Candle, type Model, analyze, features } from "./predict";

const cases = [
  { interval: "1h", model: model1h as unknown as Model, fixture: fixture1h },
  { interval: "4h", model: model4h as unknown as Model, fixture: fixture4h },
];

describe.each(cases)("parity with training/train.py ($interval)", ({ model: m, fixture }) => {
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
    predictions.forEach((p, k) => expect(p.pUp).toBeCloseTo(fixture.p_up[k], 9));
    expect(predictions.map((p) => p.confident)).toEqual(fixture.confident);
  });
});
