import { useEffect, useMemo, useState } from "react";
import { fetchClosedCandles } from "./binance";
import Chart from "./Chart";
import Mascot from "./Mascot";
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
        <div className="brand">
          <h1>
            <span className="bull-text">Bull</span> or <span className="bear-text">Bear</span>
          </h1>
          <p className="muted">BTC/USDT · next 1-hour candle</p>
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
        {state.status === "loading" && <section className="panel full">Loading latest candles…</section>}
        {state.status === "error" && <section className="panel full error">{state.message} Retrying in a minute.</section>}
        {state.status === "ready" && <Ready state={state} interval={timeFrame} now={now} />}
      </div>

      <footer className="muted">Not financial advice. Prices from Binance.</footer>
    </main>
  );
}

function Ready({ state, interval, now }: { state: Extract<State, { status: "ready" }>; interval: string; now: number }) {
  const { model, candles, latest, history, signals, low, nextClose } = state;
  const up = latest.pUp > 0.5;
  const high = latest.confident;
  const wait = Math.max(nextClose + REFRESH_DELAY_MS - now, 0);
  const right = signals.filter((s) => s.right).length;
  const t = model.tested;
  const calls = useMemo(() => {
    const past = signals.map((s) => ({ openTime: s.openTime, up: s.up }));
    return latest.confident ? [...past, { openTime: nextClose - INTERVAL_MS[interval], up }] : past;
  }, [signals, latest, nextClose, interval, up]);
  const live = (x: Tally) => (x.total ? pct(x.right / x.total) : "–");
  const lastStrong = signals[0];
  const midnight = new Date(now).setHours(0, 0, 0, 0);
  const strongToday = signals.filter((s) => s.openTime >= midnight).length + (high ? 1 : 0);
  const countdown = `${Math.floor(wait / 60_000)}:${String(Math.floor((wait % 60_000) / 1000)).padStart(2, "0")}`;

  return (
    <>
      <section className={`hero ${up ? "up" : "down"} ${high ? "strong" : "weak"}`}>
        <div className="side bull-side">
          <Mascot animal="bull" />
        </div>
        <div className="mid">
          <p className="when">
            Next hour · until {clock(nextClose)} · new call in {countdown}
          </p>
          <p key={nextClose} className={`verdict ${up ? "bull-text" : "bear-text"}`}>{up ? "Bull" : "Bear"}</p>
          <div key={nextClose} className="tug" role="img" aria-label={`Bull ${pct(latest.pUp)}, Bear ${pct(1 - latest.pUp)}`}>
            <span className="b" style={{ width: pct(latest.pUp, 1) }}>
              Bull {pct(latest.pUp)}
            </span>
            <span className="r">Bear {pct(1 - latest.pUp)}</span>
            <i className="knot" style={{ left: pct(latest.pUp, 1) }} />
          </div>
          <p className={`chip ${high ? (up ? "bull-text" : "bear-text") : ""}`}>{high ? "★ Strong signal" : "Weak signal"}</p>
          <p className="note">
            {high ? `Right about ${pct(t.confident_accuracy)} of the time.` : "About as reliable as a coin flip."}
          </p>
        </div>
        <div className="side bear-side">
          <Mascot animal="bear" />
        </div>
      </section>

      <section className="panel chart-panel">
        <h2>Live chart</h2>
        <Chart symbol={SYMBOL} interval={interval} candles={candles} calls={calls} />
      </section>

      <section className="panel score">
        <h2>Scoreboard</h2>
        <div className="tiles">
          <div className="tile">
            <p className="label">Strong · tested</p>
            <p className="num bull-text">{pct(t.confident_accuracy)}</p>
          </div>
          <div className="tile">
            <p className="label">Strong · {TRACK_RECORD_DAYS} days</p>
            <p className="num bull-text">{live({ right, total: signals.length })}</p>
          </div>
          <div className="tile">
            <p className="label">Weak · tested</p>
            <p className="num">{pct(t.low_confidence_accuracy)}</p>
          </div>
          <div className="tile">
            <p className="label">Weak · {TRACK_RECORD_DAYS} days</p>
            <p className="num">{live(low)}</p>
          </div>
        </div>
        <p className="note">A coin flip is 50%. Tested on 3 years of past data.</p>
        <div className="latest">
          <p className="label">Latest strong signal</p>
          {lastStrong ? (
            <p className="line">
              <span className={lastStrong.up ? "bull-text" : "bear-text"}>
                {lastStrong.up ? "Bull" : "Bear"} {pct(lastStrong.pct)}
              </span>{" "}
              <span className="star">★</span> · {day(lastStrong.openTime)}{" "}
              {span(lastStrong.openTime, lastStrong.openTime + INTERVAL_MS[interval])} ·{" "}
              <span className={lastStrong.right ? "bull-text" : "bear-text"}>{lastStrong.right ? "✓ Right" : "✗ Wrong"}</span>{" "}
              <span className="muted">({(lastStrong.move > 0 ? "+" : "") + pct(lastStrong.move, 2)})</span>
            </p>
          ) : (
            <p className="note">None in the last {TRACK_RECORD_DAYS} days.</p>
          )}
          <div className="facts">
            <div>
              <p className="label">Strong today</p>
              <p className="fact">{strongToday}</p>
              <p className="note">usually ~{(signals.length / TRACK_RECORD_DAYS).toFixed(1)} a day</p>
            </div>
            <div>
              <p className="label">Strong bar</p>
              <p className="fact">{Number.isNaN(latest.cutoff) ? "–" : `${pct(0.5 + latest.cutoff)}+`}</p>
              <p className="note">how sure the model must be</p>
            </div>
          </div>
        </div>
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
                  <th>Hour</th>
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
                      {s.up ? "Bull" : "Bear"} {pct(s.pct)}
                      {s.high && (
                        <span className="star" title="Strong signal">
                          {" "}★
                        </span>
                      )}
                    </td>
                    <td>{(s.move > 0 ? "+" : "") + pct(s.move, 2)}</td>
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
