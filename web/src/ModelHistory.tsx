import { useCallback, useEffect, useRef, useState } from "react";
import type { Model } from "./predict";

export type Check = Model["tested"] & {
  data_through: string;
  passed: boolean;
  problems: string[];
};

const H = 170;
const PAD = { top: 12, right: 12, bottom: 22, left: 40 };
const DAY = 86_400_000;

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const date = (d: string) =>
  new Date(`${d}T00:00:00Z`).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });

/** One release check per day for a time frame: strong-call accuracy against the simple rule. */
export default function ModelHistory({ frames }: { frames: string[] }) {
  const [history, setHistory] = useState<Record<string, Check[]> | null>(null);
  const [frame, setFrame] = useState(frames.includes("1h") ? "1h" : frames[0]);
  const [hover, setHover] = useState<number | null>(null);
  const [W, setW] = useState(600);
  const [loadFailed, setLoadFailed] = useState(false);
  const watcher = useRef<ResizeObserver>(null);
  // A callback ref, because the chart's box only exists once a frame has checks and comes back after a frame switch.
  const box = useCallback((el: HTMLDivElement | null) => {
    watcher.current?.disconnect();
    if (!el) return;
    watcher.current = new ResizeObserver(() => setW(Math.max(280, Math.round(el.clientWidth))));
    watcher.current.observe(el);
  }, []);

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}models/history.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setHistory)
      .catch(() => setLoadFailed(true));
  }, []);

  const checks = history?.[frame] ?? [];
  const times = checks.map((c) => Date.parse(`${c.data_through}T00:00:00Z`));
  const t0 = Math.min(...times) - DAY;
  const t1 = Math.max(...times) + DAY;
  const lows = checks.flatMap((c) => [
    c.confident_accuracy - c.confident_ci95,
    c.baseline_accuracy,
  ]);
  const highs = checks.map((c) => c.confident_accuracy + c.confident_ci95);
  const y0 = Math.floor(Math.min(...lows) * 100 - 0.5) / 100;
  const y1 = Math.ceil(Math.max(...highs) * 100 + 0.5) / 100;
  const x = (t: number) =>
    PAD.left + ((t - t0) / (t1 - t0)) * (W - PAD.left - PAD.right);
  const y = (v: number) =>
    PAD.top + ((y1 - v) / (y1 - y0)) * (H - PAD.top - PAD.bottom);
  const line = (v: (c: Check) => number) =>
    checks.map((c, i) => `${i ? "L" : "M"}${x(times[i])},${y(v(c))}`).join("");
  const band =
    checks
      .map(
        (c, i) =>
          `${i ? "L" : "M"}${x(times[i])},${y(c.confident_accuracy + c.confident_ci95)}`,
      )
      .join("") +
    [...checks]
      .reverse()
      .map(
        (c, i) =>
          `L${x(times[checks.length - 1 - i])},${y(c.confident_accuracy - c.confident_ci95)}`,
      )
      .join("") +
    "Z";
  const ticks = Array.from(
    { length: Math.round((y1 - y0) * 100) + 1 },
    (_, i) => y0 + i / 100,
  ).filter(
    (_, i, all) => all.length <= 6 || i % Math.ceil(all.length / 6) === 0,
  );
  const shown = checks[hover ?? checks.length - 1];
  const failed = checks.filter((c) => !c.passed).length;

  return (
    <section className="history">
      <div className="history-head">
        <h3>Model history</h3>
        <div className="history-frames" role="tablist">
          {frames.map((f) => (
            <button
              key={f}
              role="tab"
              aria-selected={f === frame}
              className={f === frame ? "on" : ""}
              onClick={() => {
                setFrame(f);
                setHover(null);
              }}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {loadFailed ? (
        <p className="muted">Couldn't load the model history.</p>
      ) : !history ? (
        <p className="muted">Loading…</p>
      ) : !checks.length ? (
        <p className="muted">No checks recorded yet.</p>
      ) : (
        <>
          <p className="history-legend">
            <span>
              <span className="key strong" /> Strong calls, with margin
            </span>
            <span>
              <span className="key rule" /> Simple rule
            </span>
            <span>
              <span className="key failed" /> Held back
            </span>
          </p>
          <div ref={box}>
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="history-chart"
              role="img"
              aria-label={`${frame} model checks over time`}
              onPointerLeave={() => setHover(null)}
            >
              {ticks.map((v) => (
                <g key={v}>
                  <line
                    className="grid"
                    x1={PAD.left}
                    x2={W - PAD.right}
                    y1={y(v)}
                    y2={y(v)}
                  />
                  <text
                    className="axis"
                    x={PAD.left - 6}
                    y={y(v) + 4}
                    textAnchor="end"
                  >
                    {(v * 100).toFixed(0)}%
                  </text>
                </g>
              ))}
              <text
                className="axis"
                x={x(times[0])}
                y={H - 6}
                textAnchor={checks.length > 1 ? "start" : "middle"}
              >
                {date(checks[0].data_through)}
              </text>
              {checks.length > 1 && (
                <text
                  className="axis"
                  x={x(times[times.length - 1])}
                  y={H - 6}
                  textAnchor="end"
                >
                  {date(checks[checks.length - 1].data_through)}
                </text>
              )}
              <path className="band" d={band} />
              <path
                className="rule-line"
                d={line((c) => c.baseline_accuracy)}
              />
              <path
                className="strong-line"
                d={line((c) => c.confident_accuracy)}
              />
              {checks.map((c, i) => (
                <g key={c.data_through}>
                  {(checks.length === 1 || hover === i) && (
                    <line
                      className="ci"
                      x1={x(times[i])}
                      x2={x(times[i])}
                      y1={y(c.confident_accuracy + c.confident_ci95)}
                      y2={y(c.confident_accuracy - c.confident_ci95)}
                    />
                  )}
                  {(!c.passed || hover === i || i === checks.length - 1) && (
                    <circle
                      className={c.passed ? "dot" : "dot failed"}
                      cx={x(times[i])}
                      cy={y(c.confident_accuracy)}
                      r={hover === i ? 5.5 : 4}
                    />
                  )}
                  {checks.length === 1 && (
                    <circle
                      className="rule-dot"
                      cx={x(times[i])}
                      cy={y(c.baseline_accuracy)}
                      r={4}
                    />
                  )}
                  <rect
                    className="hit"
                    x={
                      x(times[i]) -
                      Math.max(
                        6,
                        (W - PAD.left - PAD.right) / checks.length / 2,
                      )
                    }
                    width={Math.max(
                      12,
                      (W - PAD.left - PAD.right) / checks.length,
                    )}
                    y={0}
                    height={H}
                    onPointerEnter={() => setHover(i)}
                  />
                </g>
              ))}
            </svg>
          </div>
          <p className="history-readout">
            <b>{date(shown.data_through)}</b> · strong{" "}
            {pct(shown.confident_accuracy)} ± {pct(shown.confident_ci95)} · rule{" "}
            {pct(shown.baseline_accuracy)} ·{" "}
            {shown.passed ? (
              <span className="bull-text">✓ went live</span>
            ) : (
              <span className="bear-text">✗ held back</span>
            )}
            {!shown.passed && (
              <span className="muted"> {shown.problems.join(" ")}</span>
            )}
          </p>
          <p className="fine muted">
            {checks.length} check{checks.length === 1 ? "" : "s"}, {failed} held
            back. Each night re-tests the same 3 years moved forward by one day,
            so neighboring points share almost all their data: a flat line means
            stable, not proven again.
          </p>
        </>
      )}
    </section>
  );
}
