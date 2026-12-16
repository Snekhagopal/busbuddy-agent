"use client";

import { useState } from "react";
import { type Bus, busType, rupees, siteName } from "@/lib/agent";
import { Berth, Chair, Star } from "./Icons";

type Props = { buses: Bus[]; pickKey: string; cheapest: number; children?: React.ReactNode };

/** One company and bus type, with every departure as a button. Times look like an Indian number plate. */
export function BusCard({ buses, pickKey, cheapest, children }: Props) {
  const [chosen, setChosen] = useState("");
  const bus = buses.find((b) => b.key === chosen) ?? buses.find((b) => b.key === pickKey) ?? buses.reduce((low, b) => (b.price < low.price ? b : low));
  const picked = buses.some((b) => b.key === pickKey);
  return (
    <li className={`overflow-hidden rounded-xl bg-white ${picked ? "outline-3 outline-petrol" : ""}`}>
      {picked && <p className="bg-petrol px-4 py-1.5 text-[15px] font-semibold text-white">BusBuddy’s pick</p>}
      <div className="grid gap-x-5 gap-y-4 p-4 sm:grid-cols-[auto_1fr_auto]">
        <span className="hidden size-12 place-items-center rounded-lg bg-mist text-petrol sm:grid">{bus.sleeper ? <Berth /> : <Chair />}</span>
        <div className="min-w-0">
          <h3 className="text-xl font-bold leading-tight wrap-anywhere">{bus.operator}</h3>
          <p className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[15px] text-soft">
            {busType(bus)}
            {bus.rating && (
              <span className="inline-flex items-center gap-1 rounded bg-good px-1.5 py-0.5 text-sm font-semibold text-white" aria-label={`Rated ${bus.rating} of 5`}>
                <Star />{bus.rating}
              </span>
            )}
            {bus.site && <span>on {siteName(bus.site)}</span>}
          </p>
          <div className="mt-3.5 flex flex-wrap gap-2" role="group" aria-label={`${bus.operator} departures`}>
            {buses.map((b) => (
              <button key={b.key} type="button" aria-pressed={b.key === bus.key} onClick={() => setChosen(b.key)} disabled={buses.length === 1}
                className={`rounded-md border-2 px-2.5 py-1 text-lg font-bold tabular-nums leading-tight focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-petrol
                            ${b.key === bus.key ? "border-ink bg-plate" : "border-line bg-white hover:border-ink"}`}>
                {b.departs}
              </button>
            ))}
          </div>
          {bus.departs < "04:00" && <p className="mt-2 text-[15px] text-alert">Leaves after midnight. Check which date to book.</p>}
          {!!bus.reviews?.length && (
            <ul className="mt-3 space-y-0.5 text-[15px]">{bus.reviews.map((r, i) => <li key={i}>“{r}”</li>)}</ul>
          )}
        </div>
        <div className="flex items-center justify-between gap-4 sm:flex-col sm:items-end sm:justify-start">
          <p className="sm:text-right">
            <span className="text-3xl font-bold tabular-nums leading-none">{rupees(bus.price)}</span>
            <span className={`block text-sm ${bus.price === cheapest ? "font-semibold text-good" : "text-soft"}`}>
              {bus.price === cheapest ? "Lowest fare" : bus.url ? "listed fare" : "sample fare"}
            </span>
          </p>
          {bus.url?.startsWith("https://") && (
            <a href={bus.url} target="_blank" rel="noopener noreferrer" aria-label={`Book ${bus.operator} on ${siteName(bus.site)}`}
              className={`rounded-lg px-5 py-2.5 font-semibold whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-petrol
                          ${picked ? "bg-plate text-ink hover:bg-[#ffd84d]" : "bg-petrol text-white hover:bg-petrol-dark"}`}>
              Go to booking
            </a>
          )}
        </div>
      </div>
      {children}
    </li>
  );
}
