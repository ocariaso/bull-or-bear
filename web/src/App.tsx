import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchClosedCandles } from "./binance";
import Chart, { type Focus, type Tick, type TipContent } from "./Chart";
import { explain } from "./explain";
import { day, span } from "./time";
import Benchmark from "./Benchmark";
import Mascot, { SplitLogo } from "./Mascot";
import ModelUpdate from "./ModelUpdate";
import TimeFramePicker from "./TimeFramePicker";
import { type Candle, INTERVAL_MS, type Model, type Prediction, analyze, parseModel } from "./predict";

const SYMBOL = "BTCUSDT";
const TIME_FRAMES = [
  { id: "15m", name: "15 minutes", ready: false },
  { id: "30m", name: "30 minutes", ready: true },
  { id: "1h", name: "1 hour", ready: true },
  { id: "4h", name: "4 hours", ready: true },
  { id: "1d", name: "1 day", ready: false },
];
const TRACK_RECORD_DAYS = 30;
const HIT_MAP_CALLS = 24;
const REFRESH_DELAY_MS = 10_000;

type Signal = { openTime: number; up: boolean; pct: number; right: boolean; move: number; high: boolean };
type Tally = { right: number; total: number };

type State =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; model: Model; candles: Candle[]; latest: Prediction; history: Signal[]; signals: Signal[]; low: Tally; nextClose: number };

const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const signed = (x: number, digits = 2) => `${x > 0 ? "+" : ""}${pct(x, digits)}`;
const price = (x: number) => x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
/** Describes a duration like "24 hours" or "4 days". */
const duration = (ms: number) => (ms < 2 * 86_400_000 ? `${Math.round(ms / 3_600_000)} hours` : `${Math.round(ms / 86_400_000)} days`);

async function load(interval: string, signal: AbortSignal): Promise<State> {
  const response = await fetch(`${import.meta.env.BASE_URL}models/${interval}.json`, { signal });
  if (!response.ok) throw new Error(`Couldn't load the ${interval} model (HTTP ${response.status}).`);
  const model = parseModel(await response.json(), interval);
  const step = INTERVAL_MS[interval];
  const windowCandles = Math.ceil((TRACK_RECORD_DAYS * 86_400_000) / step);
  const candles = await fetchClosedCandles(SYMBOL, interval, model.lags + model.confidence_window + windowCandles + 1, signal);
  const predictions = analyze(candles, model);
  const latest = predictions.at(-1);
  const last = candles.length - 1;
  if (!latest || latest.index !== last || Date.now() - candles[last].openTime > 3 * step) {
    throw new Error("The latest candles have a gap or are out of date, so there's no safe prediction right now.");
  }

  const since = Date.now() - TRACK_RECORD_DAYS * 86_400_000;
  const settled = predictions.filter(
    (p) => p.openTime >= since && p.index + 1 < candles.length && candles[p.index + 1].openTime === p.openTime + step,
  );
  const history = settled
    .map((p) => {
      const move = candles[p.index + 1].close / candles[p.index].close - 1;
      const up = p.pUp > 0.5;
      return { openTime: p.openTime + step, up, pct: up ? p.pUp : 1 - p.pUp, right: up === move > 0, move, high: p.confident };
    })
    .reverse();
  const signals = history.filter((s) => s.high);
  const lowCalls = history.filter((s) => !s.high);
  const low = { right: lowCalls.filter((s) => s.right).length, total: lowCalls.length };

  return { status: "ready", model, candles, latest, history, signals, low, nextClose: candles[last].openTime + 2 * step };
}

export default function App() {
  const [timeFrame, setTimeFrame] = useState("1h");
  const [state, setState] = useState<State>({ status: "loading" });
  const [tick, setTick] = useState<Tick | null>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: number;
    let due = Infinity;
    let busy = false;
    const controller = new AbortController();
    const schedule = (at: number) => {
      due = at;
      timer = window.setTimeout(run, Math.max(at - Date.now(), 0));
    };
    const run = () => {
      busy = true;
      load(timeFrame, controller.signal)
        .then((s) => {
          if (cancelled) return;
          setState(s);
          if (s.status === "ready") schedule(s.nextClose + REFRESH_DELAY_MS);
        })
        .catch((e: Error) => {
          if (cancelled) return;
          setState({ status: "error", message: e.message });
          schedule(Date.now() + 60_000);
        })
        .finally(() => (busy = false));
    };
    // Timers can fire late after the laptop sleeps or the tab is hidden, so catch up when the page is seen again.
    const wake = () => {
      if (document.visibilityState !== "visible" || busy || Date.now() < due) return;
      window.clearTimeout(timer);
      run();
    };
    document.addEventListener("visibilitychange", wake);
    window.addEventListener("focus", wake);
    setState({ status: "loading" });
    setTick(null);
    run();
    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", wake);
      window.removeEventListener("focus", wake);
    };
  }, [timeFrame]);

  const candles = state.status === "ready" ? state.candles : [];
  const lastClosed = candles.at(-1);
  const live = tick && lastClosed && tick.openTime > lastClosed.openTime ? tick : null;
  const current = live?.close ?? lastClosed?.close;
  const change = live ? live.close / live.open - 1 : undefined;
  const day24 = candles.filter((c) => c.openTime > Date.now() - 86_400_000);
  const high24 = day24.length ? Math.max(...day24.map((c) => c.high), live?.high ?? 0) : undefined;
  const low24 = day24.length ? Math.min(...day24.map((c) => c.low), live?.low ?? Infinity) : undefined;
  const dir = change === undefined ? "" : change >= 0 ? "bull-text" : "bear-text";

  return (
    <main>
      <header className="ticker">
        <div className="logo">
          <SplitLogo />
          <h1>
            <span className="bull-text">Bull</span> or <span className="bear-text">Bear</span>
          </h1>
        </div>
        <div className="market">
          <img className="coin" src={`${import.meta.env.BASE_URL}btc.svg`} alt="Bitcoin" />
          <dl className="quotes">
            <div>
              <dt>BTC/USDT</dt>
              <dd className={dir}>{current ? price(current) : "–"}</dd>
            </div>
            <div>
              <dt>{timeFrame === "1h" ? "This hour" : `This ${timeFrame} candle`}</dt>
              <dd className={dir}>{change === undefined ? "–" : signed(change)}</dd>
            </div>
            <div className="wide-only">
              <dt>24h high</dt>
              <dd>{high24 ? Math.round(high24).toLocaleString("en-US") : "–"}</dd>
            </div>
            <div className="wide-only">
              <dt>24h low</dt>
              <dd>{low24 ? Math.round(low24).toLocaleString("en-US") : "–"}</dd>
            </div>
          </dl>
        </div>
        <TimeFramePicker frames={TIME_FRAMES} value={timeFrame} onChange={setTimeFrame} />
      </header>

      <div className="layout">
        {state.status === "loading" && (
          <div className="loading full" role="status" aria-label="Loading latest candles">
            <SplitLogo />
          </div>
        )}
        {state.status === "error" && <section className="panel full error">{state.message} Retrying in a minute.</section>}
        {state.status === "ready" && <Ready state={state} interval={state.model.interval} onTick={setTick} />}
        {state.status === "ready" && <ModelUpdate model={state.model} />}
      </div>

      <footer>
        © {new Date().getFullYear()}{" "}
        <a href="https://github.com/ocariaso" target="_blank" rel="noreferrer">
          <svg viewBox="0 0 16 16" aria-hidden="true">
            <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
          </svg>
          ocariaso
        </a>
        . All rights reserved.
      </footer>
    </main>
  );
}

/** Counts down to a moment, re-rendering only itself once a second. */
function Countdown({ to }: { to: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);
  const wait = Math.max(to - now, 0);
  const two = (n: number) => String(n).padStart(2, "0");
  const [hrs, mins, secs] = [Math.floor(wait / 3_600_000), Math.floor((wait % 3_600_000) / 60_000), Math.floor((wait % 60_000) / 1000)];
  return <span className="mono">{hrs ? `${hrs}:${two(mins)}:${two(secs)}` : `${mins}:${two(secs)}`}</span>;
}

type ReadyProps = { state: Extract<State, { status: "ready" }>; interval: string; onTick: (tick: Tick) => void };

// Memoized so live price ticks in the ticker bar don't redraw the chart panels and the calls table.
const Ready = memo(function Ready({ state, interval, onTick }: ReadyProps) {
  const { model, candles, latest, history, signals, low, nextClose } = state;
  const up = latest.pUp > 0.5;
  const high = latest.confident;
  const right = signals.filter((s) => s.right).length;
  const t = model.tested;
  const calls = useMemo(() => {
    const past = signals.map((s) => ({ openTime: s.openTime, up: s.up }));
    return latest.confident ? [...past, { openTime: nextClose - INTERVAL_MS[interval], up }] : past;
  }, [signals, latest, nextClose, interval, up]);
  const step = INTERVAL_MS[interval];
  const currentOpen = nextClose - step;
  const byOpen = useMemo(() => new Map(history.map((s) => [s.openTime, s])), [history]);
  const [selected, setSelected] = useState<number | null>(null);
  useEffect(() => setSelected(null), [nextClose]);
  const reasons = useMemo(() => {
    const upTo = selected === null ? candles.length - 1 : candles.findIndex((k) => k.openTime === selected - step);
    return upTo < 0 ? [] : explain(candles.slice(0, upTo + 1), model).filter((r) => Math.abs(r.push) > 0.005).slice(0, 3);
  }, [candles, model, selected, step]);
  const [focusIndex, setFocusIndex] = useState(0);
  useEffect(() => setFocusIndex(0), [nextClose, selected]);
  const selectedCall = selected === null ? undefined : byOpen.get(selected);

  const action = window.matchMedia("(hover: none)").matches ? "Tap" : "Click";
  const tip = (openTime: number): TipContent => {
    const title = `${day(openTime)} ${span(openTime, openTime + step)}`;
    if (openTime === currentOpen) {
      return {
        title,
        lines: [
          { text: `Call: ${up ? "BULL" : "BEAR"} ${pct(up ? latest.pUp : 1 - latest.pUp)}${high ? " ★" : ""}`, tone: up ? "bull" : "bear" },
          { text: `In progress · ${action.toLowerCase()} for the reasons`, tone: "muted" },
        ],
      };
    }
    const s = byOpen.get(openTime);
    if (!s) return { title, lines: [{ text: "No call stored for this candle", tone: "muted" }] };
    return {
      title,
      lines: [
        { text: `Call: ${s.up ? "BULL" : "BEAR"} ${pct(s.pct)}${s.high ? " ★" : ""}`, tone: s.up ? "bull" : "bear" },
        { text: `${s.right ? "✓ Right" : "✗ Wrong"} (${signed(s.move)})`, tone: s.right ? "bull" : "bear" },
        { text: `${action} for the reasons`, tone: "muted" },
      ],
    };
  };
  const [whyOpen, setWhyOpen] = useState(false);
  const [benchOpen, setBenchOpen] = useState(false);
  const closeBench = useCallback(() => setBenchOpen(false), []);
  const select = (openTime: number) => {
    if (openTime === currentOpen) setSelected(null);
    else if (byOpen.has(openTime)) setSelected(openTime);
    else return;
    setWhyOpen(true);
  };
  const chartPanel = useRef<HTMLElement>(null);
  const selectFromList = (openTime: number) => {
    select(openTime);
    requestAnimationFrame(() => chartPanel.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }));
  };
  useEffect(() => {
    if (!whyOpen) return;
    const close = (e: KeyboardEvent) => e.key === "Escape" && setWhyOpen(false);
    document.addEventListener("keydown", close);
    return () => document.removeEventListener("keydown", close);
  }, [whyOpen]);
  const callOpen = selected ?? currentOpen;
  const focused = reasons[focusIndex] ?? reasons[0];
  const focus = useMemo<Focus | undefined>(
    () => (focused ? { from: candles[focused.from].openTime, to: candles[focused.to].openTime, label: focused.label } : undefined),
    [focused, candles],
  );
  const live = (x: Tally) =>
    x.total ? (
      <>
        {pct(x.right / x.total)} <small>{x.right}/{x.total}</small>
      </>
    ) : (
      "–"
    );
  const lastStrong = signals[0];
  const midnight = new Date().setHours(0, 0, 0, 0);
  const strongToday = signals.filter((s) => s.openTime >= midnight).length + (high ? 1 : 0);
  const hits = history.slice(0, HIT_MAP_CALLS).reverse();
  const hitSpan = duration(HIT_MAP_CALLS * INTERVAL_MS[interval]);

  return (
    <>
      <div className="side">
        <section className={`panel signal ${up ? "up" : "down"} ${high ? "strong" : "weak"}`}>
          <h2>
            Signal <small>
              {span(nextClose - INTERVAL_MS[interval], nextClose)} · closes in <Countdown to={nextClose} />
            </small>
          </h2>
          <div className="faceoff">
            <div className="bull-side">
              <Mascot animal="bull" />
            </div>
            <p key={nextClose} className={`verdict ${up ? "bull-text" : "bear-text"}`}>
              {up ? "Bull" : "Bear"}
            </p>
            <div className="bear-side">
              <Mascot animal="bear" />
            </div>
          </div>
          <div key={nextClose} className="tug" role="img" aria-label={`Bull ${pct(latest.pUp)}, Bear ${pct(1 - latest.pUp)}`}>
            <span className="b" style={{ width: pct(latest.pUp, 1) }}>
              Bull {pct(latest.pUp)}
            </span>
            <span className="r">Bear {pct(1 - latest.pUp)}</span>
            <i className="knot" style={{ left: pct(latest.pUp, 1) }} />
          </div>
          <div className="meta">
            <span className={`chip ${high ? (up ? "bull-text" : "bear-text") : ""}`}>{high ? "★ Strong signal" : "Weak signal"}</span>
            {reasons.length > 0 && (
              <button className={`why-toggle ${whyOpen ? "open" : ""}`} aria-expanded={whyOpen} onClick={() => setWhyOpen(!whyOpen)}>
                Why? {whyOpen ? "▾" : "▸"}
              </button>
            )}
          </div>
          <p className="disclaimer">Analysis, not financial advice. Calls can be wrong.</p>
        </section>

        <section className="panel score">
          <h2>
            Scoreboard
            <button className="bench-link" onClick={() => setBenchOpen(true)}>
              Benchmark ▸
            </button>
          </h2>
          {benchOpen && <Benchmark frames={TIME_FRAMES} onClose={closeBench} />}
          <div className="tiles">
            <div className="tile">
              <p className="label">Strong · tested</p>
              <p className="num bull-text">
                {pct(t.confident_accuracy)} <small>± {pct(t.confident_ci95)}</small>
              </p>
            </div>
            <div className="tile">
              <p className="label">Strong · {TRACK_RECORD_DAYS}d replay</p>
              <p className="num">{live({ right, total: signals.length })}</p>
            </div>
            <div className="tile">
              <p className="label">Weak · tested</p>
              <p className="num">{pct(t.low_confidence_accuracy)}</p>
            </div>
            <div className="tile">
              <p className="label">Weak · {TRACK_RECORD_DAYS}d replay</p>
              <p className="num">{live(low)}</p>
            </div>
          </div>
          <p className="note fine">
            Replays run today's model over recent candles it also learned from, so they can look better than the tested numbers.
          </p>
          <dl className="facts">
            <dt>Latest strong</dt>
            <dd>
              {lastStrong ? (
                <>
                  <span className={lastStrong.up ? "bull-text" : "bear-text"}>
                    {lastStrong.up ? "Bull" : "Bear"} {pct(lastStrong.pct)}
                  </span>{" "}
                  <span className="star">★</span> {lastStrong.right ? "✓" : "✗"}{" "}
                  <span className="muted">{day(lastStrong.openTime)}</span>
                </>
              ) : (
                "none yet"
              )}
            </dd>
            <dt>Strong today</dt>
            <dd>
              {strongToday} <span className="muted">· usual {(signals.length / TRACK_RECORD_DAYS).toFixed(1)}/day</span>
            </dd>
            <dt>Strong bar</dt>
            <dd>{Number.isNaN(latest.cutoff) ? "–" : `${pct(0.5 + latest.cutoff)}+`}</dd>
          </dl>
          <div className="hitmap">
            <h3>
              Last {hitSpan}{" "}
              <small>
                {hits.filter((h) => h.right).length} of {hits.length} right · <span className="star">★</span> strong
              </small>
            </h3>
            <div className="hits" role="img" aria-label={`${hits.filter((h) => h.right).length} of ${hits.length} calls right in the last ${hitSpan}`}>
              {hits.map((h) => (
                <span
                  key={h.openTime}
                  className={h.right ? "ok" : "no"}
                  title={`${day(h.openTime)} ${span(h.openTime, h.openTime + INTERVAL_MS[interval])}: ${h.up ? "Bull" : "Bear"} ${pct(h.pct)}, ${h.right ? "right" : "wrong"} (${signed(h.move)})`}
                >
                  {h.high && "★"}
                  {h.right ? "✓" : "✗"}
                </span>
              ))}
            </div>
            <p className="axis">
              <span>{hitSpan} ago</span>
              <span>now</span>
            </p>
          </div>
        </section>
      </div>

      <section className="panel chart-panel" ref={chartPanel}>
        <h2>
          BTC/USDT · {interval} <small>prices from Binance · ▲▼ strong calls</small>
        </h2>
        {whyOpen && reasons.length > 0 && (
          <div className="why" role="dialog" aria-label="Reasons for the call">
            <button className="why-close" aria-label="Close reasons" onClick={() => setWhyOpen(false)}>
              ×
            </button>
            <p className="label">
              {reasons.length} biggest reasons for the {selected !== null && `${day(callOpen)} `}
              {span(callOpen, callOpen + step)} call
            </p>
            {selectedCall && (
              <p className="picked">
                <span className={selectedCall.up ? "bull-text" : "bear-text"}>
                  {selectedCall.up ? "BULL" : "BEAR"} {pct(selectedCall.pct)}
                  {selectedCall.high ? " ★" : ""}
                </span>{" "}
                <span className={selectedCall.right ? "bull-text" : "bear-text"}>
                  {selectedCall.right ? "✓ Right" : "✗ Wrong"} ({signed(selectedCall.move)})
                </span>
              </p>
            )}
            <ul>
              {reasons.map((r, k) => (
                <li
                  key={r.key}
                  className={k === focusIndex ? "on" : ""}
                  tabIndex={0}
                  onMouseEnter={() => setFocusIndex(k)}
                  onFocus={() => setFocusIndex(k)}
                  onClick={() => setFocusIndex(k)}
                >
                  <span className={r.push > 0 ? "bull-text" : "bear-text"}>{r.push > 0 ? "▲ Bull" : "▼ Bear"}</span> {r.text}
                </li>
              ))}
            </ul>
            <p className="fine muted">
              {selected !== null && (
                <button className="back" onClick={() => setSelected(null)}>
                  ← current call
                </button>
              )}{" "}
              The model's view, not advice. {action} a candle to see its call.
            </p>
          </div>
        )}
        <Chart symbol={SYMBOL} interval={interval} candles={candles} calls={calls} focus={focus} onTick={onTick} tip={tip} onSelect={select} picked={selected ?? undefined} />
      </section>

      <section className="panel calls">
        <h2>
          Past calls{" "}
          <small>
            <span className="star">★</span> strong · {signals.length} of {history.length} · replayed by today's model
          </small>
        </h2>
        {history.length === 0 ? (
          <p className="note">No calls yet.</p>
        ) : (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>{interval === "1h" ? "Hour" : "Candle"}</th>
                  <th>Call</th>
                  <th>Move</th>
                  <th aria-label="Result" />
                </tr>
              </thead>
              <tbody>
                {history.map((s) => (
                  <tr
                    key={s.openTime}
                    className={s.openTime === selected ? "picked-row" : ""}
                    tabIndex={0}
                    title={`${action} to see why`}
                    role="button"
                    onClick={() => selectFromList(s.openTime)}
                    onKeyDown={(e) => {
                      if (e.key !== "Enter" && e.key !== " ") return;
                      e.preventDefault();
                      selectFromList(s.openTime);
                    }}
                  >
                    <td>
                      {day(s.openTime)} {span(s.openTime, s.openTime + INTERVAL_MS[interval])}
                    </td>
                    <td className={s.up ? "bull-text" : "bear-text"}>
                      {s.up ? "BULL" : "BEAR"} {pct(s.pct)}
                      {s.high && (
                        <span className="star" title="Strong signal">
                          {" "}★
                        </span>
                      )}
                    </td>
                    <td className={s.move > 0 ? "bull-text" : "bear-text"}>{signed(s.move)}</td>
                    <td className={s.right ? "bull-text" : "bear-text"}>{s.right ? "✓" : "✗"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
});
