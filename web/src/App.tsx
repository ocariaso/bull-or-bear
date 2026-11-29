import { useEffect, useMemo, useState } from "react";
import { fetchClosedCandles } from "./binance";
import Chart from "./Chart";
import { type Candle, INTERVAL_MS, type Model, type Prediction, analyze } from "./predict";

const SYMBOL = "BTCUSDT";
const TIME_FRAMES = [
  { id: "15m", ready: false },
  { id: "1h", ready: true },
  { id: "4h", ready: false },
  { id: "1d", ready: false },
];
const TRACK_RECORD_DAYS = 30;
const REFRESH_DELAY_MS = 10_000;

type Signal = { openTime: number; up: boolean; pct: number; right: boolean; move: number; high: boolean };
type Tally = { right: number; total: number };

type State =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; model: Model; candles: Candle[]; latest: Prediction; history: Signal[]; signals: Signal[]; low: Tally; nextClose: number };

const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
const clock = (t: number) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const day = (t: number) => new Date(t).toLocaleDateString([], { month: "short", day: "numeric" });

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

  return (
    <main>
      <header className="top">
        <div>
          <h1>Bull or Bear</h1>
          <p className="muted">BTC/USDT · next-candle direction</p>
        </div>
        <nav className="frames" aria-label="Time frame">
          {TIME_FRAMES.map((f) => (
            <button key={f.id} disabled={!f.ready} aria-pressed={f.id === timeFrame} onClick={() => setTimeFrame(f.id)}>
              {f.id}
              {!f.ready && <small>soon</small>}
            </button>
          ))}
        </nav>
      </header>

      <div className="layout">
        {state.status === "loading" && <section className="card full">Loading latest candles…</section>}
        {state.status === "error" && <section className="card full error">{state.message} Retrying in a minute.</section>}
        {state.status === "ready" && <Ready state={state} interval={timeFrame} now={now} />}
      </div>

      <footer className="muted">
        Analysis, not financial advice. Past accuracy doesn't guarantee future results. Data from Binance.
      </footer>
    </main>
  );
}

function Ready({ state, interval, now }: { state: Extract<State, { status: "ready" }>; interval: string; now: number }) {
  const { model, candles, latest, history, signals, low, nextClose } = state;
  const [showAll, setShowAll] = useState(false);
  const rows = showAll ? history : signals;
  const up = latest.pUp > 0.5;
  const high = latest.confident;
  const wait = Math.max(nextClose + REFRESH_DELAY_MS - now, 0);
  const right = signals.filter((s) => s.right).length;
  const t = model.tested;
  const calls = useMemo(() => {
    const past = signals.map((s) => ({ openTime: s.openTime, up: s.up }));
    return latest.confident ? [...past, { openTime: nextClose - INTERVAL_MS[interval], up }] : past;
  }, [signals, latest, nextClose, interval, up]);
  const live = (x: Tally) => (x.total ? `${x.right} of ${x.total} right (${pct(x.right / x.total)})` : "none yet");

  return (
    <>
      <section className={`card prediction ${high ? "" : "low"}`}>
        <p className="muted">
          {interval} candle closing at {clock(nextClose)}
        </p>
        <p className={`call ${up ? "bull" : "bear"}`}>{up ? "Bull" : "Bear"}</p>
        <div className="meter" role="img" aria-label={`Bull ${pct(latest.pUp)}, Bear ${pct(1 - latest.pUp)}`}>
          <span className="bull" style={{ width: pct(latest.pUp, 1) }}>Bull {pct(latest.pUp)}</span>
          <span className="bear" style={{ width: pct(1 - latest.pUp, 1) }}>Bear {pct(1 - latest.pUp)}</span>
        </div>
        <p className={`badge ${high ? (up ? "bull-text" : "bear-text") : ""}`}>{high ? "High confidence" : "Low confidence"}</p>
        <p className="muted small">
          {high
            ? `Calls like this were right ${pct(t.confident_accuracy, 1)} of the time in testing.`
            : `Calls like this were right ${pct(t.low_confidence_accuracy, 1)} of the time in testing, close to a coin flip. High-confidence calls: ${pct(t.confident_accuracy, 1)}.`}
        </p>
        <p className="muted small">
          Next update in {Math.floor(wait / 60_000)}:{String(Math.floor((wait % 60_000) / 1000)).padStart(2, "0")}
        </p>
      </section>

      <section className="card stats">
        <h2>Track record</h2>
        <div>
          <p className="label">High confidence · ~{pct(t.coverage)} of hours · in testing</p>
          <p className="value">
            {pct(t.confident_accuracy, 1)} right <span className="muted">± {pct(t.confident_ci95, 1)}</span>
          </p>
          <p className="muted small">
            Live, last {TRACK_RECORD_DAYS} days: {live({ right, total: signals.length })} · simple rule: {pct(t.baseline_accuracy, 1)}
          </p>
        </div>
        <div>
          <p className="label">Low confidence · the other hours · in testing</p>
          <p className="value">
            {pct(t.low_confidence_accuracy, 1)} right <span className="muted">± {pct(t.low_confidence_ci95, 1)}</span>
          </p>
          <p className="muted small">
            Live, last {TRACK_RECORD_DAYS} days: {live(low)}
          </p>
        </div>
        <p className="muted small">Tested on {t.period}, data the model never saw. Small live samples swing a lot.</p>
      </section>

      <section className="card chart-card">
        <Chart symbol={SYMBOL} interval={interval} candles={candles} calls={calls} />
        <p className="muted small">▲▼ high-confidence calls on the candle they predicted · live price from Binance</p>
      </section>

      <section className="card calls">
        <h2>Calls, last {TRACK_RECORD_DAYS} days</h2>
        <div className="toggle" role="group" aria-label="Which calls to list">
          <button aria-pressed={!showAll} onClick={() => setShowAll(false)}>
            High confidence <span className="muted">{signals.length}</span>
          </button>
          <button aria-pressed={showAll} onClick={() => setShowAll(true)}>
            All calls <span className="muted">{history.length}</span>
          </button>
        </div>
        {rows.length === 0 ? (
          <p className="muted small">No calls yet.</p>
        ) : (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Candle close</th>
                  <th>Call</th>
                  <th>Move</th>
                  <th aria-label="Result" />
                </tr>
              </thead>
              <tbody>
                {rows.map((s) => (
                  <tr key={s.openTime} className={s.high ? "" : "low-row"}>
                    <td>
                      {day(s.openTime + INTERVAL_MS[interval])} {clock(s.openTime + INTERVAL_MS[interval])}
                    </td>
                    <td className={s.up ? "bull-text" : "bear-text"}>
                      {s.up ? "Bull" : "Bear"} {pct(s.pct)}
                    </td>
                    <td>{pct(s.move, 2)}</td>
                    <td>{s.right ? "✓" : "✗"}</td>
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
