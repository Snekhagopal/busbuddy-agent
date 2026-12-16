export type Mode = "live" | "demo";

export type Bus = {
  key: string;
  operator: string;
  departs: string;
  ac: boolean;
  sleeper: boolean;
  price: number;
  rating: number | null;
  site?: string; // live buses
  url?: string;
  reviews?: string[]; // practice buses
};

export type BusList = { from: string; to: string; date: string; buses: Bus[] };
export type Wishes = { ac: boolean | null; sleeper: boolean | null; max_price: number | null; time_of_day: string | null };
export type SeatSpot = { seat: string; type: string; free: boolean };
export type Offer = { id: string; key: string; seat: string; date: string; seats: SeatSpot[] };

export type AgentEvent =
  | { type: "step"; node: string; detail: string }
  | ({ type: "buses" } & BusList)
  | ({ type: "understood" } & Wishes)
  | { type: "compared"; fits: number; found: number }
  | { type: "pick"; key: string }
  | ({ type: "approve" } & Offer)
  | { type: "done"; text: string; hold_id: string }
  | { type: "error"; text: string };

/** A refusal from the agent, with its HTTP status (409: that seat is not free). */
export class AgentError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

/** Post to the agent and call onEvent for every line it sends. */
export async function ask(path: "/api/book" | "/api/answer", body: object, onEvent: (event: AgentEvent) => void, signal?: AbortSignal) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    const problem = await response.json().catch(() => null);
    throw new AgentError(typeof problem?.detail === "string" ? problem.detail : "The agent did not answer. Try again.", response.status);
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  let ended = false;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (rest + value).split("\n");
    rest = lines.pop() ?? "";
    for (const line of lines) {
      const event = JSON.parse(line) as AgentEvent;
      ended ||= event.type === "done" || event.type === "error" || event.type === "approve";
      onEvent(event);
    }
  }
  if (!ended) throw new Error("The agent stopped before it finished. Try again.");
}

export const rupees = (amount: number) => "₹" + amount.toLocaleString("en-IN");
export const niceDate = (iso: string) =>
  new Date(iso + "T00:00:00").toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short" });
export const busType = (bus: Bus) => `${bus.ac ? "AC" : "Non-AC"} ${bus.sleeper ? "sleeper" : "seater"}`;
export const siteName = (site = "") =>
  ({ "easemytrip.com": "EaseMyTrip", "abhibus.com": "AbhiBus", "redbus.in": "redBus", "makemytrip.com": "MakeMyTrip" })[site] ?? site;
