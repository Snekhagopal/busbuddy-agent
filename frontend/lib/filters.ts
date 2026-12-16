import type { Bus, Wishes } from "./agent";

export type Filters = { times: string[]; cooling: string[]; kinds: string[]; maxPrice: number | null; operators: string[] };
export const NO_FILTERS: Filters = { times: [], cooling: [], kinds: [], maxPrice: null, operators: [] };

export const TIMES: { id: string; label: string; hours: string; has: (hour: number) => boolean }[] = [
  { id: "morning", label: "Morning", hours: "4 am to 12 pm", has: (h) => h >= 4 && h < 12 },
  { id: "afternoon", label: "Afternoon", hours: "12 to 5 pm", has: (h) => h >= 12 && h < 17 },
  { id: "evening", label: "Evening", hours: "4 to 9 pm", has: (h) => h >= 16 && h < 21 },
  { id: "night", label: "Night", hours: "7 pm to 4 am", has: (h) => h >= 19 || h < 4 },
];

export function matches(bus: Bus, f: Filters): boolean {
  const hour = Number(bus.departs.slice(0, 2));
  return (
    (!f.times.length || TIMES.some((t) => f.times.includes(t.id) && t.has(hour))) &&
    (!f.cooling.length || f.cooling.includes(bus.ac ? "AC" : "Non-AC")) &&
    (!f.kinds.length || f.kinds.includes(bus.sleeper ? "Sleeper" : "Seater")) &&
    (f.maxPrice === null || bus.price <= f.maxPrice) &&
    (!f.operators.length || f.operators.includes(bus.operator))
  );
}

/** The agent ticks the filters for you from what it understood. */
export const fromWishes = (w: Wishes): Filters => ({
  ...NO_FILTERS,
  times: w.time_of_day ? [w.time_of_day] : [],
  cooling: w.ac === null ? [] : [w.ac ? "AC" : "Non-AC"],
  kinds: w.sleeper === null ? [] : [w.sleeper ? "Sleeper" : "Seater"],
  maxPrice: w.max_price,
});

export const wishWords = (w: Wishes): string[] =>
  [
    w.ac === null ? "" : w.ac ? "AC" : "Non-AC",
    w.sleeper === null ? "" : w.sleeper ? "Sleeper" : "Seater",
    w.time_of_day ? w.time_of_day[0].toUpperCase() + w.time_of_day.slice(1) : "",
    w.max_price ? `Up to ₹${w.max_price.toLocaleString("en-IN")}` : "",
  ].filter(Boolean);

/** Why this bus, in facts we can check. The model's own reasons could be made up, so we count instead. */
export function reasons(pick: Bus, fitting: Bus[]): string[] {
  const others = fitting.filter((b) => b.key !== pick.key);
  if (!others.length) return ["The only bus that fits everything you asked for"];
  const found: string[] = [];
  const cheaper = others.filter((b) => b.price < pick.price).length;
  if (!cheaper) found.push(`Lowest fare of the ${fitting.length} that fit`);
  else {
    const top = Math.max(...fitting.map((b) => b.price));
    if (pick.price < top) found.push(`₹${(top - pick.price).toLocaleString("en-IN")} less than the dearest one that fits`);
  }
  const rated = others.filter((b) => b.rating);
  if (pick.rating && rated.length && rated.every((b) => b.rating! <= pick.rating!)) found.push(`Best rating of the ones that fit: ${pick.rating}`);
  else if (pick.rating) found.push(`Rated ${pick.rating} of 5`);
  if (!pick.rating && !pick.reviews) found.push("No rating listed, so check reviews on the bus site");
  if (pick.reviews?.length) found.push(`Passengers say: “${pick.reviews[0]}”`);
  return found;
}

const TOPICS = [
  /(?:(?:under|below|within|up to|max(?:imum)?|less than)\s*)?(?:₹|rs\.?|inr)?\s*\b\d{3,5}\b\s*(?:rupees|rs)?/gi, // budget
  /\b(?:at |in the )?(?:night|evening|morning|afternoon)\b/gi,
  /\b(?:non[- ]?)?ac\b/gi,
  /\b(?:sleeper|seater)\b/gi,
];

/** Add a follow-up to the old wishes. "Under 350" replaces "under 1000": given both, the model kept the old one. */
export function mergeWishes(old: string, added: string): string {
  const kept = TOPICS.reduce((text, topic) => (added.search(topic) >= 0 ? text.replace(topic, "") : text), old);
  const tidy = kept.replace(/\s+/g, " ").replace(/(?:\s*,)+/g, ",").replace(/^[\s,.]+|[\s,.]+$/g, "");
  return [added, tidy].filter(Boolean).join(". ");
}
