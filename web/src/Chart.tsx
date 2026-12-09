import {
  CandlestickSeries,
  type CandlestickData,
  ColorType,
  type IChartApi,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
  TickMarkType,
  createChart,
  createSeriesMarkers,
} from "lightweight-charts";
import { useEffect, useRef, useState } from "react";
import type { Candle } from "./predict";

export type Call = { openTime: number; up: boolean };
export type Focus = { from: number; to: number; label: string };
export type TipContent = { title: string; lines: { text: string; tone?: "bull" | "bear" | "muted" }[] };
export type Tick = { openTime: number; open: number; high: number; low: number; close: number };

const STREAMS = ["wss://data-stream.binance.vision/ws", "wss://stream.binance.com:9443/ws"];
const VISIBLE_CANDLES = 72;
const STREAM_TIMEOUT_MS = 15_000;

const toTime = (ms: number) => (ms / 1000) as Time;
const toDate = (t: Time) => new Date((t as number) * 1000);
const clock = (d: Date) => d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });

// Times stay in UTC so every candle is unique across daylight-saving changes; only the labels use local time.
const localTime = {
  localization: { timeFormatter: (t: Time) => `${toDate(t).toLocaleDateString([], { day: "numeric", month: "short" })} ${clock(toDate(t))}` },
  tickMarkFormatter: (t: Time, type: TickMarkType) => {
    const d = toDate(t);
    if (type === TickMarkType.Year) return String(d.getFullYear());
    if (type === TickMarkType.Month) return d.toLocaleDateString([], { month: "short" });
    if (type === TickMarkType.DayOfMonth) return String(d.getDate());
    return clock(d);
  },
};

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
    series: {
      upColor: v("--bull"),
      downColor: v("--bear"),
      wickUpColor: v("--bull"),
      wickDownColor: v("--bear"),
      borderUpColor: v("--bull"),
      borderDownColor: v("--bear"),
    },
    bull: v("--bull"),
    bear: v("--bear"),
    focus: v("--star"),
  };
}

type Props = {
  symbol: string;
  interval: string;
  candles: Candle[];
  calls: Call[];
  focus?: Focus;
  onTick?: (tick: Tick) => void;
  tip?: (openTime: number) => TipContent | null;
  /** The candle whose call is being explained; the chart marks it and scrolls to it if it's off-screen. */
  picked?: number;
  onSelect?: (openTime: number) => void;
};

export default function Chart({ symbol, interval, candles, calls, focus, onTick, tip, onSelect, picked }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const tickHandler = useRef(onTick);
  tickHandler.current = onTick;
  const chart = useRef<IChartApi>(null);
  const series = useRef<ISeriesApi<"Candlestick">>(null);
  const markers = useRef<ISeriesMarkersPluginApi<Time>>(null);
  const openTimes = useRef(new Map<Time, number>());
  const selectHandler = useRef(onSelect);
  selectHandler.current = onSelect;
  const [hover, setHover] = useState<{ openTime: number; x: number; y: number; width: number } | null>(null);

  useEffect(() => {
    const theme = themeOptions();
    const c = createChart(container.current!, {
      ...theme.chart,
      autoSize: true,
      // Let vertical swipes on phones scroll the page instead of being captured by the chart.
      handleScroll: { vertTouchDrag: false },
      localization: localTime.localization,
      timeScale: { ...theme.chart.timeScale, timeVisible: true, secondsVisible: false, tickMarkFormatter: localTime.tickMarkFormatter },
    });
    const s = c.addSeries(CandlestickSeries, { ...theme.series, borderVisible: true });
    chart.current = c;
    c.subscribeCrosshairMove((param) => {
      const openTime = param.time === undefined ? undefined : openTimes.current.get(param.time);
      setHover(openTime === undefined || !param.point ? null : { openTime, x: param.point.x, y: param.point.y, width: c.paneSize().width });
    });
    c.subscribeClick((param) => {
      const openTime = param.time === undefined ? undefined : openTimes.current.get(param.time);
      if (openTime !== undefined) selectHandler.current?.(openTime);
    });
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
    openTimes.current = new Map(candles.map((k) => [toTime(k.openTime), k.openTime]));
    const color = themeOptions().focus;
    const inFocus = (k: Candle) => focus !== undefined && k.openTime >= focus.from && k.openTime <= focus.to;
    series.current!.setData(candles.map((k) => (inFocus(k) ? { ...toBar(k), borderColor: color, wickColor: color } : toBar(k))));
    if (first) chart.current!.timeScale().setVisibleLogicalRange({ from: candles.length - VISIBLE_CANDLES, to: candles.length + 2 });
  }, [candles, focus]);

  useEffect(() => {
    const { bull, bear, focus: focusColor } = themeOptions();
    const all: SeriesMarker<Time>[] = calls.map((call) => ({
      time: toTime(call.openTime),
      position: call.up ? "belowBar" : "aboveBar",
      color: call.up ? bull : bear,
      shape: call.up ? "arrowUp" : "arrowDown",
    }));
    if (focus) all.push({ time: toTime(focus.to), position: "aboveBar", color: focusColor, shape: "circle", text: focus.label });
    if (picked !== undefined) all.push({ time: toTime(picked), position: "belowBar", color: focusColor, shape: "arrowUp", text: "this call" });
    markers.current!.setMarkers(all.sort((a, b) => (a.time as number) - (b.time as number)));
  }, [calls, focus, picked]);

  useEffect(() => {
    if (picked === undefined) return;
    const index = candles.findIndex((k) => k.openTime === picked);
    const range = chart.current!.timeScale().getVisibleLogicalRange();
    if (index < 0 || !range || (index > range.from + 2 && index < range.to - 2)) return;
    const width = range.to - range.from;
    chart.current!.timeScale().setVisibleLogicalRange({ from: index - width / 2, to: index + width / 2 });
  }, [picked, candles]);

  useEffect(() => {
    let ws: WebSocket;
    let attempt = 0;
    let timer: number;
    let watchdog: number;
    let closed = false;
    const connect = () => {
      ws = new WebSocket(`${STREAMS[attempt % STREAMS.length]}/${symbol.toLowerCase()}@kline_${interval}`);
      const socket = ws;
      const resetWatchdog = () => {
        window.clearTimeout(watchdog);
        watchdog = window.setTimeout(() => socket.close(), STREAM_TIMEOUT_MS);
      };
      resetWatchdog();
      ws.onmessage = (e) => {
        attempt = 0;
        resetWatchdog();
        const k = JSON.parse(e.data).k;
        if (!k || ![k.t, +k.o, +k.h, +k.l, +k.c].every(Number.isFinite)) return;
        tickHandler.current?.({ openTime: k.t, open: +k.o, high: +k.h, low: +k.l, close: +k.c });
        try {
          series.current?.update({ time: toTime(k.t), open: +k.o, high: +k.h, low: +k.l, close: +k.c });
          openTimes.current.set(toTime(k.t), k.t);
        } catch {
          // Ignore updates older than the last bar, which can arrive right after a refresh.
        }
      };
      ws.onerror = () => socket.close();
      ws.onclose = () => {
        window.clearTimeout(watchdog);
        if (closed) return;
        attempt++;
        timer = window.setTimeout(connect, Math.min(30_000, 2_000 * attempt));
      };
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(timer);
      window.clearTimeout(watchdog);
      ws.close();
    };
  }, [symbol, interval]);

  const content = hover && tip ? tip(hover.openTime) : null;
  return (
    <div className="chart-wrap">
      <div className="chart" ref={container} />
      {hover && content && (
        <div className="chart-tip" style={{ left: Math.max(4, Math.min(hover.x > hover.width - 230 ? hover.x - 224 : hover.x + 14, hover.width - 214)), top: Math.max(hover.y - 10, 4) }}>
          <p className="tip-title">{content.title}</p>
          {content.lines.map((line, k) => (
            <p key={k} className={line.tone === "bull" ? "bull-text" : line.tone === "bear" ? "bear-text" : line.tone === "muted" ? "muted" : ""}>
              {line.text}
            </p>
          ))}
        </div>
      )}
    </div>
  );
}
