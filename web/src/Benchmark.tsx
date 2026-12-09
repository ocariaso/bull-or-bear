import { useEffect, useRef, useState } from "react";
import ModelHistory from "./ModelHistory";
import { type Model, parseModel } from "./predict";

export type BenchmarkFrame = { id: string; ready: boolean };

const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;

/** Compares every time frame's tested accuracy, read from each model file. */
export default function Benchmark({ frames, onClose }: { frames: BenchmarkFrame[]; onClose: () => void }) {
  const [tested, setTested] = useState<Record<string, Model["tested"] | null>>({});
  const close = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    frames
      .filter((f) => f.ready)
      .forEach((f) =>
        fetch(`${import.meta.env.BASE_URL}models/${f.id}.json`)
          .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
          .then((m: unknown) => setTested((all) => ({ ...all, [f.id]: parseModel(m, f.id).tested })))
          .catch(() => setTested((all) => ({ ...all, [f.id]: null }))),
      );
    close.current?.focus();
    const escape = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", escape);
    return () => document.removeEventListener("keydown", escape);
  }, [frames, onClose]);

  return (
    <div className="bench-backdrop" onClick={onClose}>
      <section className="bench" role="dialog" aria-modal="true" aria-label="Model benchmark" onClick={(e) => e.stopPropagation()}>
        <button ref={close} className="why-close" aria-label="Close benchmark" onClick={onClose}>
          ×
        </button>
        <h2>Model benchmark</h2>
        <p className="note">
          Each model is tested on the last 3 years of data it never saw. A model only goes live if its strong calls still
          beat the simple rule after allowing for its margin of error.
        </p>
        <div className="bench-scroll">
          <table>
            <thead>
              <tr>
                <th>Time frame</th>
                <th>Strong calls ★</th>
                <th>Simple rule</th>
                <th>Edge</th>
                <th className="bench-extra">Weak calls</th>
                <th className="bench-extra">Strong share</th>
                <th className="bench-extra">Tested on</th>
              </tr>
            </thead>
            <tbody>
              {frames.map((f) => {
                const t = tested[f.id];
                if (!f.ready) {
                  return (
                    <tr key={f.id} className="bench-locked">
                      <td>{f.id}</td>
                      <td colSpan={6}>Coming soon</td>
                    </tr>
                  );
                }
                if (t === null) {
                  return (
                    <tr key={f.id}>
                      <td>{f.id}</td>
                      <td colSpan={6} className="muted">
                        Couldn't load this model.
                      </td>
                    </tr>
                  );
                }
                if (!t) {
                  return (
                    <tr key={f.id}>
                      <td>{f.id}</td>
                      <td colSpan={6} className="muted">
                        Loading…
                      </td>
                    </tr>
                  );
                }
                const edge = t.confident_accuracy - t.baseline_accuracy;
                return (
                  <tr key={f.id}>
                    <td>
                      <b>{f.id}</b>
                    </td>
                    <td className="bull-text">
                      {pct(t.confident_accuracy)} <span className="muted">± {pct(t.confident_ci95)}</span>
                    </td>
                    <td>{pct(t.baseline_accuracy)}</td>
                    <td className={edge > 0 ? "bull-text" : "bear-text"}>
                      {edge > 0 ? "+" : ""}
                      {(edge * 100).toFixed(1)} pts
                    </td>
                    <td className="bench-extra">{pct(t.low_confidence_accuracy)}</td>
                    <td className="bench-extra">{pct(t.coverage, 0)}</td>
                    <td className="bench-extra muted">{t.period.replace(" to ", " → ")}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <dl className="bench-legend">
          <dt>Strong calls</dt>
          <dd>The model's most confident 10% of calls (★), with its 95% margin of error.</dd>
          <dt>Simple rule</dt>
          <dd>Bet against the biggest recent moves, on the same share of candles. The bar every model must beat.</dd>
          <dt>Weak calls</dt>
          <dd>All other calls. A coin flip is 50%.</dd>
        </dl>
        <ModelHistory frames={frames.filter((f) => f.ready).map((f) => f.id)} />
        <p className="fine muted">Updated automatically whenever a model is retrained.</p>
      </section>
    </div>
  );
}
