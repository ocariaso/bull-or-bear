import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchClosedCandles } from "./binance";

const rows = () => {
  const now = Date.now();
  return [
    [now - 7_200_000, "100", "110", "90", "105", "12", now - 3_600_001],
    [now - 3_600_000, "105", "115", "95", "110", "15", now - 1],
    [now, "110", "112", "108", "111", "3", now + 3_599_999],
  ];
};

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("fetchClosedCandles", () => {
  it("fails over when a Binance request times out", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn((_url: RequestInfo | URL, init?: RequestInit) => {
      if (fetchMock.mock.calls.length === 1) {
        return new Promise<Response>((_, reject) => {
          init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
        });
      }
      return Promise.resolve(new Response(JSON.stringify(rows())));
    });
    vi.stubGlobal("fetch", fetchMock);

    const request = fetchClosedCandles("BTCUSDT", "1h", 1, new AbortController().signal);
    await vi.advanceTimersByTimeAsync(15_000);

    await expect(request).resolves.toEqual([{ openTime: Date.now() - 3_600_000, open: 105, high: 115, low: 95, close: 110, volume: 15 }]);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("drops the still-forming candle even when the visitor's clock runs fast", async () => {
    vi.stubGlobal("fetch", vi.fn((url: RequestInfo | URL) =>
      Promise.resolve(new Response(String(url).includes("endTime") ? "[]" : JSON.stringify(rows())))));
    vi.useFakeTimers({ now: Date.now() + 10 * 60_000, toFake: ["Date"] });

    const candles = await fetchClosedCandles("BTCUSDT", "1h", 5, new AbortController().signal);
    expect(candles.map((c) => c.close)).toEqual([105, 110]);
  });

  it("does not try another host after the caller aborts", async () => {
    const controller = new AbortController();
    controller.abort();
    const fetchMock = vi.fn((_url: RequestInfo | URL, init?: RequestInit) => {
      if (init?.signal?.aborted) return Promise.reject(new DOMException("Aborted", "AbortError"));
      return Promise.resolve(new Response("[]"));
    });
    vi.stubGlobal("fetch", fetchMock);

    await expect(fetchClosedCandles("BTCUSDT", "1h", 1, controller.signal)).rejects.toMatchObject({ name: "AbortError" });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
