import { describe, expect, it } from "vitest";
import type { Candle } from "./predict";
import { summarizeMarket } from "./MarketPulse";

const hour = 3_600_000;

function candles(count: number, volume: (index: number) => number): Candle[] {
  const start = Date.UTC(2026, 0, 1);
  return Array.from({ length: count }, (_, i) => {
    const close = 100 + i / 100;
    return {
      openTime: start + i * hour,
      open: close - 0.01,
      high: close + 0.1,
      low: close - 0.1,
      close,
      volume: volume(i),
    };
  });
}

describe("summarizeMarket", () => {
  it("compares the latest 24 hours with the previous 30 daily windows", () => {
    const data = candles(31 * 24, (i) => (i >= 30 * 24 ? 20 : 10));
    const result = summarizeMarket(data, "1h");

    expect(result).not.toBeNull();
    expect(result!.closes).toHaveLength(24);
    expect(result!.change).toBeCloseTo(data.at(-1)!.close / data.at(-24)!.open - 1);
    expect(result!.volumeRatio).toBeCloseTo(2);
  });

  it("does not summarize a 24-hour window with a candle gap", () => {
    const data = candles(31 * 24, () => 10);
    data.splice(data.length - 12, 1);

    expect(summarizeMarket(data, "1h")).toBeNull();
  });
});
