import { useEffect, useMemo, useState } from "react";
import { fetchClosedCandles } from "./binance";
import Chart, { type Tick } from "./Chart";
import Mascot, { SplitLogo } from "./Mascot";
import { type Candle, INTERVAL_MS, type Model, type Prediction, analyze } from "./predict";

const SYMBOL = "BTCUSDT";
const TIME_FRAMES = [
  { id: "15m", ready: false },
  { id: "1h", ready: true },
  { id: "4h", ready: true },
  { id: "1d", ready: false },
];
const TRACK_RECORD_DAYS = 30;
const HIT_MAP_CALLS = 24;
const REFRESH_DELAY_MS = 10_000;
const NOT_READY = "Coming when we can prove it works";

type Signal = { openTime: number; up: boolean; pct: number; right: boolean; move: number; high: boolean };
type Tally = { right: number; total: number };

type State =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; model: Model; candles: Candle[]; latest: Prediction; history: Signal[]; signals: Signal[]; low: Tally; nextClose: number };

const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const signed = (x: number, digits = 2) => `${x > 0 ? "+" : ""}${pct(x, digits)}`;
const price = (x: number) => x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const day = (t: number) => new Date(t).toLocaleDateString([], { month: "short", day: "numeric" });
/** Describes a duration like "24 hours" or "4 days". */
const duration = (ms: number) => (ms < 2 * 86_400_000 ? `${Math.round(ms / 3_600_000)} hours` : `${Math.round(ms / 86_400_000)} days`);
const hour = (t: number) => new Date(t).toLocaleTimeString([], { hour: "numeric" });

/** Formats a candle's span like "4–5 PM", keeping AM/PM on both ends when it changes. */
const span = (start: number, end: number) => {
  const [a, b] = [hour(start), hour(end)];
  const suffix = (s: string) => s.split(" ").slice(1).join(" ");
  return suffix(a) && suffix(a) === suffix(b) ? `${a.split(" ")[0]}–${b}` : `${a}–${b}`;
};

async function load(interval: string): Promise<State> {
  const model: Model = await (await fetch(`${import.meta.env.BASE_URL}models/${interval}.json`)).json();
  const step = INTERVAL_MS[interval];
  const windowCandles = Math.ceil((TRACK_RECORD_DAYS * 86_400_000) / step);
  const candles = await fetchClosedCandles(SYMBOL, interval, model.lags + model.confidence_window + windowCandles + 1);
  const predictions = analyze(candles, model);
  const latest = predictions.at(-1);
  const last = candles.length - 1;
  if (!latest || latest.index !== last || Date.now() - candles[last].openTime > 3 * step) {
    throw new Error("The latest candles have a gap or are out of date, so there's no safe prediction right now.");
  }

  const since = Date.now() - TRACK_RECORD_DAYS * 86_400_000;
  const settled = predictions.filter((p) => p.openTime >= since && p.index + 1 < candles.length);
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
  const [hint, setHint] = useState(false);

  useEffect(() => {
    if (!hint) return;
    const id = window.setTimeout(() => setHint(false), 2500);
    return () => window.clearTimeout(id);
  }, [hint]);
  const [now, setNow] = useState(Date.now());

  useEffect(() => {
    let cancelled = false;
    let timer: number;
    const run = () =>
      load(timeFrame)
        .then((s) => {
          if (cancelled) return;
          setState(s);
          if (s.status === "ready") timer = window.setTimeout(run, Math.max(s.nextClose - Date.now(), 0) + REFRESH_DELAY_MS);
        })
        .catch((e: Error) => {
          if (cancelled) return;
          setState({ status: "error", message: e.message });
          timer = window.setTimeout(run, 60_000);
        });
    setState({ status: "loading" });
    setTick(null);
    run();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [timeFrame]);

  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  const candles = state.status === "ready" ? state.candles : [];
  const lastClosed = candles.at(-1);
  const live = tick && lastClosed && tick.openTime > lastClosed.openTime ? tick : null;
  const current = live?.close ?? lastClosed?.close;
  const change = live ? live.close / live.open - 1 : undefined;
  const day24 = candles.filter((c) => c.openTime > now - 86_400_000);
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
        <nav className="frames" aria-label="Time frame">
          {TIME_FRAMES.map((f) => (
            <button
              key={f.id}
              aria-disabled={!f.ready}
              aria-pressed={f.id === timeFrame}
              title={f.ready ? undefined : NOT_READY}
              onClick={() => (f.ready ? setTimeFrame(f.id) : setHint(true))}
            >
              {f.id}
              {!f.ready && <small>soon</small>}
            </button>
          ))}
          {hint && (
            <p className="hint" role="status">
              {NOT_READY}
            </p>
          )}
        </nav>
      </header>

      <div className="layout">
        {state.status === "loading" && (
          <div className="loading full" role="status" aria-label="Loading latest candles">
            <SplitLogo />
          </div>
        )}
        {state.status === "error" && <section className="panel full error">{state.message} Retrying in a minute.</section>}
        {state.status === "ready" && <Ready state={state} interval={timeFrame} now={now} onTick={setTick} />}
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

type ReadyProps = { state: Extract<State, { status: "ready" }>; interval: string; now: number; onTick: (tick: Tick) => void };

function Ready({ state, interval, now, onTick }: ReadyProps) {
  const { model, candles, latest, history, signals, low, nextClose } = state;
  const up = latest.pUp > 0.5;
  const high = latest.confident;
  const wait = Math.max(nextClose - now, 0);
  const right = signals.filter((s) => s.right).length;
  const t = model.tested;
  const calls = useMemo(() => {
    const past = signals.map((s) => ({ openTime: s.openTime, up: s.up }));
    return latest.confident ? [...past, { openTime: nextClose - INTERVAL_MS[interval], up }] : past;
  }, [signals, latest, nextClose, interval, up]);
  const live = (x: Tally) => (x.total ? pct(x.right / x.total) : "–");
  const two = (n: number) => String(n).padStart(2, "0");
  const [hrs, mins, secs] = [Math.floor(wait / 3_600_000), Math.floor((wait % 3_600_000) / 60_000), Math.floor((wait % 60_000) / 1000)];
  const countdown = hrs ? `${hrs}:${two(mins)}:${two(secs)}` : `${mins}:${two(secs)}`;
  const lastStrong = signals[0];
  const midnight = new Date(now).setHours(0, 0, 0, 0);
  const strongToday = signals.filter((s) => s.openTime >= midnight).length + (high ? 1 : 0);
  const hits = history.slice(0, HIT_MAP_CALLS).reverse();
  const hitSpan = duration(HIT_MAP_CALLS * INTERVAL_MS[interval]);

  return (
    <>
      <div className="side">
        <section className={`panel signal ${up ? "up" : "down"} ${high ? "strong" : "weak"}`}>
          <h2>
            Signal <small>
              {span(nextClose - INTERVAL_MS[interval], nextClose)} · closes in <span className="mono">{countdown}</span>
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
          </div>
        </section>

        <section className="panel score">
          <h2>
            Scoreboard
          </h2>
          <div className="tiles">
            <div className="tile">
              <p className="label">Strong · tested</p>
              <p className="num bull-text">{pct(t.confident_accuracy)}</p>
            </div>
            <div className="tile">
              <p className="label">Strong · {TRACK_RECORD_DAYS}d</p>
              <p className="num bull-text">{live({ right, total: signals.length })}</p>
            </div>
            <div className="tile">
              <p className="label">Weak · tested</p>
              <p className="num">{pct(t.low_confidence_accuracy)}</p>
            </div>
            <div className="tile">
              <p className="label">Weak · {TRACK_RECORD_DAYS}d</p>
              <p className="num">{live(low)}</p>
            </div>
          </div>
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
            <div className="hits">
              {hits.map((h) => (
                <span
                  key={h.openTime}
                  className={h.right ? "ok" : "no"}
                  title={`${day(h.openTime)} ${span(h.openTime, h.openTime + INTERVAL_MS[interval])}: ${h.up ? "Bull" : "Bear"} ${pct(h.pct)}, ${h.right ? "right" : "wrong"} (${signed(h.move)})`}
                >
                  {h.high ? "★" : h.right ? "✓" : "✗"}
                </span>
              ))}
            </div>
            <p className="axis">
              <span>{hitSpan} ago</span>
              <span>now</span>
            </p>
          </div>
          <p className="note fine">Tested on 3 years of unseen data</p>
        </section>
      </div>

      <section className="panel chart-panel">
        <h2>
          BTC/USDT · {interval} <small>prices from Binance · ▲▼ strong calls</small>
        </h2>
        <Chart symbol={SYMBOL} interval={interval} candles={candles} calls={calls} onTick={onTick} />
      </section>

      <section className="panel calls">
        <h2>
          Past calls{" "}
          <small>
            <span className="star">★</span> strong · {signals.length} of {history.length}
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
                  <tr key={s.openTime}>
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
}
