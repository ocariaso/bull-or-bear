export const day = (t: number) => new Date(t).toLocaleDateString([], { month: "short", day: "numeric" });

/** Formats a time like "4 PM", or "4:30 PM" when it isn't on the hour. */
export const hour = (t: number) =>
  new Date(t).toLocaleTimeString([], new Date(t).getMinutes() ? { hour: "numeric", minute: "2-digit" } : { hour: "numeric" });

/** Formats a candle's span like "4–5 PM" or "4:30–5 PM", keeping AM/PM on both ends when it changes. */
export const span = (start: number, end: number) => {
  const [a, b] = [hour(start), hour(end)];
  const suffix = (s: string) => s.split(" ").slice(1).join(" ");
  return suffix(a) && suffix(a) === suffix(b) ? `${a.split(" ")[0]}–${b}` : `${a}–${b}`;
};
