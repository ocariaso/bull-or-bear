import { useEffect, useRef, useState } from "react";

export type TimeFrame = { id: string; name: string; ready: boolean };

const NOT_READY = "Locked ones unlock when we can prove they work.";

/** A clock button showing the current time frame, opening a menu of all of them. */
export default function TimeFramePicker({ frames, value, onChange }: { frames: TimeFrame[]; value: string; onChange: (id: string) => void }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const outside = (e: PointerEvent) => !ref.current?.contains(e.target as Node) && setOpen(false);
    const escape = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  return (
    <div className="tf" ref={ref}>
      <button className="tf-button" aria-haspopup="listbox" aria-expanded={open} title="Time frame" onClick={() => setOpen(!open)}>
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
          <path d="M8 4.5V8l2.5 1.5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
        {value}
        <span className="tf-chevron">{open ? "▴" : "▾"}</span>
      </button>
      {open && (
        <div className="tf-menu">
          <ul role="listbox" aria-label="Time frame">
            {frames.map((f) => (
              <li
                key={f.id}
                role="option"
                aria-selected={f.id === value}
                aria-disabled={!f.ready}
                tabIndex={f.ready ? 0 : -1}
                onClick={() => {
                  if (!f.ready) return;
                  onChange(f.id);
                  setOpen(false);
                }}
                onKeyDown={(e) => e.key === "Enter" && f.ready && (onChange(f.id), setOpen(false))}
              >
                <b title={f.name}>{f.id}</b>
                <span className="tf-state">
                  {f.ready ? (
                    f.id === value ? "✓" : ""
                  ) : (
                    <>
                      <svg viewBox="0 0 16 16" aria-hidden="true">
                        <path d="M4 7V5a4 4 0 1 1 8 0v2h1v8H3V7h1zm2 0h4V5a2 2 0 1 0-4 0v2z" fill="currentColor" />
                      </svg>
                      soon
                    </>
                  )}
                </span>
              </li>
            ))}
          </ul>
          <p className="fine muted">{NOT_READY}</p>
        </div>
      )}
    </div>
  );
}
