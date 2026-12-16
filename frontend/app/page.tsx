"use client";

import { useEffect, useRef, useState } from "react";
import { AgentPanel } from "@/components/AgentPanel";
import { BusCard } from "@/components/BusCard";
import { FilterPanel } from "@/components/FilterPanel";
import { BusFace } from "@/components/Icons";
import { SeatMap } from "@/components/SeatMap";
import { type Search, SearchBar } from "@/components/SearchBar";
import { type AgentEvent, type Bus, type BusList, type Mode, type Offer, type Wishes, AgentError, ask, niceDate } from "@/lib/agent";
import { type Filters, NO_FILTERS, fromWishes, matches, mergeWishes } from "@/lib/filters";

type Trip = {
  asked: string; steps: { node: string; detail: string }[]; list?: BusList; wishes?: Wishes; fits: number | null;
  pick: string; offer?: Offer; waiting: boolean; holdId: string; text: string; error: string; stopped: boolean;
};
const EMPTY: Trip = { asked: "", steps: [], fits: null, pick: "", waiting: false, holdId: "", text: "", error: "", stopped: false };

/** What we know after one more event from the agent. */
function next(trip: Trip, event: AgentEvent): Trip {
  switch (event.type) {
    case "step": return { ...trip, steps: [...trip.steps, { node: event.node, detail: event.detail }] };
    case "buses": return { ...trip, list: event };
    case "understood": return { ...trip, wishes: event };
    case "compared": return { ...trip, fits: event.fits };
    case "pick": return { ...trip, pick: event.key };
    case "approve": return { ...trip, offer: event, pick: event.key, waiting: true };
    case "done": return { ...trip, text: event.text, holdId: event.hold_id };
    case "error": return { ...trip, error: event.text };
  }
}

/** Buses of one company and type go on one card. The agent's pick comes first. */
function cards(buses: Bus[], pick: string, sort: string): Bus[][] {
  const groups = new Map<string, Bus[]>();
  for (const bus of [...buses].sort((a, b) => a.departs.localeCompare(b.departs))) {
    const id = [bus.operator, bus.ac, bus.sleeper, bus.site, bus.reviews && bus.key].join("|");
    groups.set(id, [...(groups.get(id) ?? []), bus]);
  }
  const price = (g: Bus[]) => Math.min(...g.map((b) => b.price));
  const rating = (g: Bus[]) => Math.max(...g.map((b) => b.rating ?? 0));
  const has = (g: Bus[]) => Number(g.some((b) => b.key === pick));
  return [...groups.values()].sort((a, b) =>
    has(b) - has(a) || (sort === "time" ? a[0].departs.localeCompare(b[0].departs) : sort === "rating" ? rating(b) - rating(a) : price(a) - price(b)));
}

export default function Home() {
  const [mode, setMode] = useState<Mode>("live");
  const [trip, setTrip] = useState<Trip>(EMPTY);
  const [search, setSearch] = useState<Search>();
  const [filters, setFilters] = useState<Filters>(NO_FILTERS);
  const [sort, setSort] = useState("price");
  const [busy, setBusy] = useState(false);
  const [round, setRound] = useState(0);
  const results = useRef<HTMLDivElement>(null);
  const current = useRef<AbortController | null>(null); // the run in progress, so Stop or a new search can end it

  useEffect(() => {
    if (round) results.current?.scrollIntoView({ behavior: "instant", block: "start" }); // after the results have a place on the page
  }, [round]);

  async function run(path: "/api/book" | "/api/answer", body: object, refused?: (problem: AgentError) => boolean) {
    current.current?.abort(); // a newer request replaces the old one (the server stops the old run too)
    const mine = new AbortController();
    current.current = mine;
    setBusy(true);
    try {
      await ask(path, body, (event) => {
        if (mine.signal.aborted) return;
        setTrip((now) => next(now, event));
        if (event.type === "understood") setFilters(fromWishes(event));
      }, mine.signal);
    } catch (problem) {
      if (mine.signal.aborted) return;
      if (problem instanceof AgentError && refused?.(problem)) return;
      setTrip((now) => ({ ...now, error: problem instanceof Error ? problem.message : "Something went wrong. Try again." }));
    } finally {
      if (current.current === mine) {
        current.current = null;
        setBusy(false);
      }
    }
  }

  function stop() {
    current.current?.abort();
    current.current = null;
    setBusy(false);
    setTrip((now) => ({ ...now, waiting: false, stopped: true }));
    fetch("/api/cancel", { method: "POST" }).catch(() => {}); // frees the model for your next request
  }

  function start(wanted: Search, said: string) {
    setSearch(wanted);
    setFilters(NO_FILTERS);
    setTrip({ ...EMPTY, asked: said || `Any bus from ${wanted.from} to ${wanted.to}` });
    setRound((n) => n + 1);
    const text = `Book me a bus from ${wanted.from} to ${wanted.to} on ${wanted.day}. ${wanted.wishes.replaceAll("₹", "Rs ")}`.trim();
    run("/api/book", { text, mode, from_city: wanted.from, to_city: wanted.to, day: wanted.day });
  }

  const followUp = (text: string) => search && start({ ...search, wishes: mergeWishes(search.wishes, text) }, text);

  function answer(yes: boolean, seat: string) {
    if (!trip.offer) return;
    const offer = trip.offer;
    setTrip({ ...trip, waiting: false, error: "" });
    // 409: the seat was taken meanwhile. The booking still waits, so show the seat map again with that seat taken.
    run("/api/answer", { id: offer.id, yes, seat }, (problem) => {
      if (problem.status !== 409) return false;
      const seats = offer.seats.map((s) => (s.seat === seat ? { ...s, free: false } : s));
      const suggested = seats.find((s) => s.seat === offer.seat)?.free ? offer.seat : (seats.find((s) => s.free)?.seat ?? offer.seat);
      setTrip((now) => ({ ...now, offer: { ...offer, seats, seat: suggested }, waiting: true, error: problem.message }));
      return true;
    });
  }

  const all = trip.list?.buses ?? [];
  const shown = all.filter((b) => b.key === trip.pick || matches(b, filters));
  const pick = all.find((b) => b.key === trip.pick);
  const fitting = trip.wishes ? all.filter((b) => matches(b, fromWishes(trip.wishes!))) : all;
  const cheapest = Math.min(...all.map((b) => b.price));
  const filterPanel = all.length > 0 && <FilterPanel buses={all} filters={filters} onChange={setFilters} />;

  return (
    <>
      <header className="bg-petrol-dark text-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
          <p className="flex items-center gap-2.5 text-2xl font-bold"><BusFace />BusBuddy</p>
          <fieldset className="flex rounded-lg bg-white/12 p-1">
            <legend className="sr-only">Which buses to use</legend>
            {(["live", "demo"] as const).map((m) => (
              <label key={m} className="cursor-pointer rounded-md px-3.5 py-1.5 font-semibold has-checked:bg-white has-checked:text-ink has-focus-visible:outline-2 has-focus-visible:outline-plate">
                <input type="radio" name="mode" className="sr-only" checked={mode === m} disabled={busy} onChange={() => { setMode(m); setTrip(EMPTY); }} />
                {m === "live" ? "Find real buses" : "Full booking demo"}
              </label>
            ))}
          </fieldset>
        </div>
      </header>

      <main className="flex-1 bg-mist">
        <section aria-labelledby="hero-title" className="relative overflow-hidden bg-linear-to-br from-petrol-dark via-petrol to-[#1a7f8e] text-white">
          <div aria-hidden className="absolute -top-24 -right-24 size-96 rounded-full bg-plate/15 blur-3xl" />
          <div className="relative mx-auto max-w-7xl px-4 pt-12 pb-28 sm:px-6 md:pt-20 md:pb-40">
            <h1 id="hero-title" className="max-w-3xl text-4xl leading-tight font-bold md:text-6xl">Tell BusBuddy where you&rsquo;re going.</h1>
            <p className="mt-4 max-w-2xl text-lg text-white/85 md:text-xl">
              It searches the buses, reads the reviews, and picks the best seat for you, then asks before it books anything.
            </p>
          </div>
        </section>
        <div className="relative mx-auto -mt-16 max-w-7xl px-4 sm:px-6 md:-mt-24">
          <SearchBar mode={mode} busy={busy} onSearch={(s) => start(s, s.wishes)} />
          {mode === "demo" && <p className="mt-3 text-[15px] text-soft">The whole agent on 5 sample buses: it reads reviews, checks its own choice, asks you, holds the seat, then makes the payment link and the WhatsApp ticket.</p>}
        </div>

        <div ref={results} className={`mx-auto max-w-7xl scroll-mt-2 px-4 pt-8 pb-14 sm:px-6 ${trip.asked ? "min-h-dvh" : ""}`}>
          {trip.asked && (
            <div className="grid items-start gap-5 lg:grid-cols-[230px_minmax(0,1fr)_340px]">
              <aside aria-label="Filters" className="hidden lg:block">{filterPanel}</aside>

              <div className="order-last min-w-0 lg:order-none">
                <div className="flex flex-wrap items-end justify-between gap-3">
                  <div>
                    <h2 className="text-3xl font-bold leading-tight">{search?.from} to {search?.to}</h2>
                    <p className="text-soft">
                      {search && niceDate(search.day)}{trip.list ? `, ${shown.length} of ${all.length} buses` : ""}
                    </p>
                  </div>
                  {all.length > 1 && (
                    <label className="flex items-center gap-2 text-[15px] text-soft">Sort by
                      <select value={sort} onChange={(e) => setSort(e.target.value)} className="h-10 rounded-lg border border-line bg-white px-2 font-semibold text-ink">
                        <option value="price">Lowest fare</option><option value="time">Departure</option><option value="rating">Rating</option>
                      </select>
                    </label>
                  )}
                </div>
                {filterPanel && <details className="mt-3 lg:hidden"><summary className="cursor-pointer rounded-lg bg-white px-4 py-3 font-semibold">Filters</summary><div className="mt-2">{filterPanel}</div></details>}
                {mode === "live" && all.length > 0 && search && (
                  <p className="mt-3 text-[15px] text-soft">Sites list fares for a day they choose. Pick {niceDate(search.day)} on the booking page to see your real fare and free seats.</p>
                )}
                {!trip.list && busy && (
                  <div aria-hidden className="mt-4 space-y-3">{[0, 1, 2].map((i) => <div key={i} className="h-32 rounded-xl bg-white motion-safe:animate-pulse" />)}</div>
                )}
                {trip.list && !shown.length && <p className="mt-4 rounded-xl bg-white p-6 text-lg">{all.length ? "No bus matches these filters." : "No buses found on this route."}</p>}
                <ul className="mt-4 space-y-3.5">
                  {cards(shown, trip.pick, sort).map((group) => (
                    <BusCard key={[group[0].operator, group[0].ac, group[0].sleeper, group[0].site, group[0].reviews && group[0].key].join("|")} buses={group} pickKey={trip.pick} cheapest={cheapest}>
                      {trip.offer && trip.waiting && group.some((b) => b.key === trip.offer!.key) && <SeatMap key={trip.offer.seat} offer={trip.offer} busy={busy} onAnswer={answer} />}
                    </BusCard>
                  ))}
                </ul>
              </div>

              <div className="lg:sticky lg:top-4">
                <AgentPanel key={round} mode={mode} busy={busy} asked={trip.asked} listed={trip.list ? all.length : null} steps={trip.steps} wishes={trip.wishes} fits={trip.fits}
                  pick={pick} fitting={fitting} offer={trip.waiting ? trip.offer : undefined} holdId={trip.holdId} text={trip.text} error={trip.error}
                  stopped={trip.stopped} onStop={stop} onFollowUp={followUp} />
              </div>
            </div>
          )}
        </div>
      </main>

      <footer className="bg-petrol-dark px-4 py-5 text-center text-sm text-white/80">
        BusBuddy runs on a local open model. Check the fare and seats on the bus site before you pay.
      </footer>
    </>
  );
}
