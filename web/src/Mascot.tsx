import { useId } from "react";

const BULL = (
  <>
    <path d="M17 22 C 8 21, 4 14, 6 6 C 9 12, 14 15, 21 15 Z" />
    <path d="M47 22 C 56 21, 60 14, 58 6 C 55 12, 50 15, 43 15 Z" />
    <path d="M14 22 C 9 22, 6 26, 8 29 C 11 29, 15 27, 17 25 Z" />
    <path d="M50 22 C 55 22, 58 26, 56 29 C 53 29, 49 27, 47 25 Z" />
    <path d="M20 15 H44 C 48 15, 49 19, 48 24 L 45 44 C 44 50, 39 54, 32 54 C 25 54, 20 50, 19 44 L 16 24 C 15 19, 16 15, 20 15 Z" />
  </>
);

const BULL_FACE = (
  <>
    <ellipse className="snout" cx="32" cy="46" rx="11" ry="7" />
    <circle className="eye" cx="27.5" cy="46" r="1.8" />
    <circle className="eye" cx="36.5" cy="46" r="1.8" />
    <circle className="eye" cx="25" cy="30" r="2.2" />
    <circle className="eye" cx="39" cy="30" r="2.2" />
  </>
);

const BEAR = (
  <>
    <circle cx="16" cy="16" r="8" />
    <circle cx="48" cy="16" r="8" />
    <circle cx="32" cy="34" r="22" />
  </>
);

const BEAR_FACE = (
  <>
    <circle className="snout" cx="16" cy="16" r="3.5" />
    <circle className="snout" cx="48" cy="16" r="3.5" />
    <ellipse className="snout" cx="32" cy="43" rx="10" ry="8" />
    <ellipse className="eye" cx="32" cy="40" rx="3.6" ry="2.6" />
    <circle className="eye" cx="24" cy="31" r="2.2" />
    <circle className="eye" cx="40" cy="31" r="2.2" />
  </>
);

/** A bull or bear head on a round badge in the side's color. */
export default function Mascot({ animal }: { animal: "bull" | "bear" }) {
  return (
    <svg className={`mascot-badge ${animal}`} viewBox="0 0 64 64" role="img" aria-label={animal === "bull" ? "Bull" : "Bear"}>
      <circle className="badge-bg" cx="32" cy="32" r="32" />
      <g transform="translate(9.6 9.6) scale(0.7)">
        <g className="head">{animal === "bull" ? BULL : BEAR}</g>
        {animal === "bull" ? BULL_FACE : BEAR_FACE}
      </g>
    </svg>
  );
}

/** One round logo: the bull's half on the left and the bear's half on the right, split by a dark line. */
export function SplitLogo() {
  const id = useId();
  return (
    <svg className="split-logo" viewBox="0 0 64 64" role="img" aria-label="Bull or Bear">
      <defs>
        <clipPath id={`${id}-l`}>
          <rect width="32" height="64" />
        </clipPath>
        <clipPath id={`${id}-r`}>
          <rect x="32" width="32" height="64" />
        </clipPath>
      </defs>
      <g className="mascot-badge bull" clipPath={`url(#${id}-l)`}>
        <circle className="badge-bg" cx="32" cy="32" r="32" />
        <g transform="translate(9.6 9.6) scale(0.7)">
          <g className="head">{BULL}</g>
          {BULL_FACE}
        </g>
      </g>
      <g className="mascot-badge bear" clipPath={`url(#${id}-r)`}>
        <circle className="badge-bg" cx="32" cy="32" r="32" />
        <g transform="translate(9.6 9.6) scale(0.7)">
          <g className="head">{BEAR}</g>
          {BEAR_FACE}
        </g>
      </g>
      <line className="split" x1="32" y1="0" x2="32" y2="64" />
    </svg>
  );
}
