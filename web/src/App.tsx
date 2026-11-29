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

type Signal = { openTime: number; up: boolean; pct: number; right: boolean; move: number };

type State =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; model: Model; candles: Candle[]; latest: Prediction; signals: Signal[]; nextClose: number };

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
  const signals = predictions
    .filter((p) => p.confident && p.openTime >= since && p.index + 1 < candles.length)
    .map((p) => {
      const move = candles[p.index + 1].close / candles[p.index].close - 1;
      const up = p.pUp > 0.5;
      return { openTime: p.openTime + step, up, pct: up ? p.pUp : 1 - p.pUp, right: up === move > 0, move };
    })
    .reverse();

  return { status: "ready", model, candles, latest, signals, nextClose: candles[last].openTime + 2 * step };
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
  const { model, candles, latest, signals, nextClose } = state;
  const up = latest.pUp > 0.5;
  const wait = Math.max(nextClose + REFRESH_DELAY_MS - now, 0);
  const right = signals.filter((s) => s.right).length;
  const calls = useMemo(() => {
    const past = signals.map((s) => ({ openTime: s.openTime, up: s.up }));
    return latest.confident ? [...past, { openTime: nextClose - INTERVAL_MS[interval], up }] : past;
  }, [signals, latest, nextClose, interval, up]);

  return (
    <>
      <section className="card prediction">
        <p className="muted">
          {interval} candle closing at {clock(nextClose)}
        </p>
        {latest.confident ? (
          <>
            <p className={`call ${up ? "bull" : "bear"}`}>{up ? "Bull" : "Bear"}</p>
            <div className="meter" role="img" aria-label={`Bull ${pct(latest.pUp)}, Bear ${pct(1 - latest.pUp)}`}>
              <span className="bull" style={{ width: pct(latest.pUp, 1) }}>Bull {pct(latest.pUp)}</span>
              <span className="bear" style={{ width: pct(1 - latest.pUp, 1) }}>Bear {pct(1 - latest.pUp)}</span>
            </div>
          </>
        ) : (
          <>
            <p className="call none">No clear signal</p>
            <p className="muted small">The model only calls a direction on its most confident ~10% of hours.</p>
          </>
        )}
        <p className="muted small">
          Next update in {Math.floor(wait / 60_000)}:{String(Math.floor((wait % 60_000) / 1000)).padStart(2, "0")}
        </p>
      </section>

      <section className="card stats">
        <h2>Track record</h2>
        <div>
          <p className="label">Tested, {model.tested.period}</p>
          <p className="value">
            {pct(model.tested.confident_accuracy, 1)} right <span className="muted">± {pct(model.tested.confident_ci95, 1)}</span>
          </p>
          <p className="muted small">
            on {pct(model.tested.coverage)} of hours · simple rule: {pct(model.tested.baseline_accuracy, 1)}
          </p>
        </div>
        <div>
          <p className="label">Live, last {TRACK_RECORD_DAYS} days</p>
          <p className="value">{signals.length ? `${right} of ${signals.length} right (${pct(right / signals.length)})` : "No signals yet"}</p>
          <p className="muted small">small samples swing a lot</p>
        </div>
      </section>

      <section className="card chart-card">
        <Chart symbol={SYMBOL} interval={interval} candles={candles} calls={calls} />
        <p className="muted small">▲▼ the model's calls on the candle they predicted · live price from Binance</p>
      </section>

      <section className="card calls">
        <h2>Calls, last {TRACK_RECORD_DAYS} days</h2>
        {signals.length === 0 ? (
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
                {signals.map((s) => (
                  <tr key={s.openTime}>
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
