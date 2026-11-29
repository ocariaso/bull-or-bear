import {
  CandlestickSeries,
  type CandlestickData,
  ColorType,
  type IChartApi,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type Time,
  createChart,
  createSeriesMarkers,
} from "lightweight-charts";
import { useEffect, useRef } from "react";
import type { Candle } from "./predict";

export type Call = { openTime: number; up: boolean };
export type Tick = { openTime: number; open: number; high: number; low: number; close: number };

const STREAMS = ["wss://data-stream.binance.vision/ws", "wss://stream.binance.com:9443/ws"];
const VISIBLE_CANDLES = 72;

// Lightweight Charts shows UTC, so shift timestamps to display the viewer's local time.
const toTime = (ms: number) => ((ms - new Date(ms).getTimezoneOffset() * 60_000) / 1000) as Time;

const toBar = (k: Candle): CandlestickData => ({ time: toTime(k.openTime), open: k.open, high: k.high, low: k.low, close: k.close });

function themeOptions() {
  const css = getComputedStyle(document.documentElement);
  const v = (name: string) => css.getPropertyValue(name).trim();
  return {
    chart: {
      layout: { background: { type: ColorType.Solid, color: v("--card") }, textColor: v("--muted"), fontFamily: "Inter, system-ui, sans-serif" },
      grid: { vertLines: { color: v("--border") }, horzLines: { color: v("--border") } },
      rightPriceScale: { borderColor: v("--border") },
      timeScale: { borderColor: v("--border") },
    },
    series: { upColor: v("--bull"), downColor: v("--bear"), wickUpColor: v("--bull"), wickDownColor: v("--bear") },
    bull: v("--bull"),
    bear: v("--bear"),
  };
}

type Props = { symbol: string; interval: string; candles: Candle[]; calls: Call[]; onTick?: (tick: Tick) => void };

export default function Chart({ symbol, interval, candles, calls, onTick }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const tickHandler = useRef(onTick);
  tickHandler.current = onTick;
  const chart = useRef<IChartApi>(null);
  const series = useRef<ISeriesApi<"Candlestick">>(null);
  const markers = useRef<ISeriesMarkersPluginApi<Time>>(null);

  useEffect(() => {
    const theme = themeOptions();
    const c = createChart(container.current!, {
      ...theme.chart,
      autoSize: true,
      timeScale: { ...theme.chart.timeScale, timeVisible: true, secondsVisible: false },
    });
    const s = c.addSeries(CandlestickSeries, { ...theme.series, borderVisible: false });
    chart.current = c;
    series.current = s;
    markers.current = createSeriesMarkers(s);

    const scheme = window.matchMedia("(prefers-color-scheme: dark)");
    const onScheme = () => {
      const t = themeOptions();
      c.applyOptions(t.chart);
      s.applyOptions(t.series);
    };
    scheme.addEventListener("change", onScheme);
    return () => {
      scheme.removeEventListener("change", onScheme);
      c.remove();
    };
  }, []);

  useEffect(() => {
    const first = series.current!.data().length === 0;
    series.current!.setData(candles.map(toBar));
    if (first) chart.current!.timeScale().setVisibleLogicalRange({ from: candles.length - VISIBLE_CANDLES, to: candles.length + 2 });
  }, [candles]);

  useEffect(() => {
    const { bull, bear } = themeOptions();
    markers.current!.setMarkers(
      [...calls]
        .sort((a, b) => a.openTime - b.openTime)
        .map((call) => ({
          time: toTime(call.openTime),
          position: call.up ? "belowBar" : "aboveBar",
          color: call.up ? bull : bear,
          shape: call.up ? "arrowUp" : "arrowDown",
        })),
    );
  }, [calls]);

  useEffect(() => {
    let ws: WebSocket;
    let attempt = 0;
    let timer: number;
    let closed = false;
    const connect = () => {
      ws = new WebSocket(`${STREAMS[attempt % STREAMS.length]}/${symbol.toLowerCase()}@kline_${interval}`);
      ws.onmessage = (e) => {
        attempt = 0;
        const k = JSON.parse(e.data).k;
        tickHandler.current?.({ openTime: k.t, open: +k.o, high: +k.h, low: +k.l, close: +k.c });
        try {
          series.current?.update({ time: toTime(k.t), open: +k.o, high: +k.h, low: +k.l, close: +k.c });
        } catch {
          // Ignore updates older than the last bar, which can arrive right after a refresh.
        }
      };
      ws.onclose = () => {
        if (closed) return;
        attempt++;
        timer = window.setTimeout(connect, Math.min(30_000, 2_000 * attempt));
      };
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(timer);
      ws.close();
    };
  }, [symbol, interval]);

  return <div className="chart" ref={container} />;
}
