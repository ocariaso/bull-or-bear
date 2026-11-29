export const day = (t: number) => new Date(t).toLocaleDateString([], { month: "short", day: "numeric" });
export const hour = (t: number) => new Date(t).toLocaleTimeString([], { hour: "numeric" });

/** Formats a candle's span like "4–5 PM", keeping AM/PM on both ends when it changes. */
export const span = (start: number, end: number) => {
  const [a, b] = [hour(start), hour(end)];
  const suffix = (s: string) => s.split(" ").slice(1).join(" ");
  return suffix(a) && suffix(a) === suffix(b) ? `${a.split(" ")[0]}–${b}` : `${a}–${b}`;
};
