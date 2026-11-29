import { useEffect, useState } from "react";
import type { Model } from "./predict";

type Seen = Pick<Model, "trained_through" | "tested">;

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const pts = (x: number) => `${x > 0 ? "+" : ""}${(x * 100).toFixed(1)}`;

function Change({ label, from, to, show }: { label: string; from: number; to: number; show: (x: number) => string }) {
  const diff = Math.round((to - from) * 1000);
  return (
    <>
      <dt>{label}</dt>
      <dd>
        {show(from)} → <b>{show(to)}</b>{" "}
        <span className={diff > 0 ? "bull-text" : diff < 0 ? "bear-text" : "muted"}>
          {diff > 0 ? "▲" : diff < 0 ? "▼" : "="}
          {diff !== 0 && (Math.abs(diff) / 10).toFixed(1)}
        </span>
      </dd>
    </>
  );
}

/** Tells a returning visitor that this time frame's model changed since their last visit, and how. */
export default function ModelUpdate({ model }: { model: Model }) {
  const interval = model.interval;
  const [update, setUpdate] = useState<{ interval: string; before: Seen } | null>(null);

  useEffect(() => {
    const key = `bob:seen-model:${interval}`;
    try {
      const seen: Seen | null = JSON.parse(localStorage.getItem(key) ?? "null");
      if (seen && seen.trained_through !== model.trained_through) setUpdate({ interval, before: seen });
      localStorage.setItem(key, JSON.stringify({ trained_through: model.trained_through, tested: model.tested }));
    } catch {
      // Storage is blocked, so there's nothing to compare against.
    }
  }, [interval, model]);

  if (update?.interval !== interval) return null;
  const a = update.before.tested;
  const b = model.tested;
  const through = new Date(model.trained_through).toLocaleDateString(undefined, { month: "short", day: "numeric" });

  return (
    <aside className="model-update" role="status">
      <p>
        <span className="star">✦</span> <b>{interval} model updated</b> since your last visit
        <span className="muted"> · data through {through}</span>
      </p>
      <dl>
        <Change label="Strong calls" from={a.confident_accuracy} to={b.confident_accuracy} show={pct} />
        <Change label="Simple rule" from={a.baseline_accuracy} to={b.baseline_accuracy} show={pct} />
        <Change
          label="Edge (pts)"
          from={a.confident_accuracy - a.baseline_accuracy}
          to={b.confident_accuracy - b.baseline_accuracy}
          show={pts}
        />
        <Change label="Weak calls" from={a.low_confidence_accuracy} to={b.low_confidence_accuracy} show={pct} />
      </dl>
      <button onClick={() => setUpdate(null)}>Got it</button>
    </aside>
  );
}
