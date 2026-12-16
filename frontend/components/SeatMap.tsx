"use client";

import { useState } from "react";
import type { Offer, SeatSpot } from "@/lib/agent";

type Props = { offer: Offer; busy: boolean; onAnswer: (yes: boolean, seat: string) => void };

/** Practice booking: the agent suggests a seat, and you can tap another free one. */
export function SeatMap({ offer, busy, onAnswer }: Props) {
  const [seat, setSeat] = useState(offer.seat);
  const deck = (s: SeatSpot) => (s.seat.endsWith("U") ? "Upper deck" : s.seat.endsWith("L") ? "Lower deck" : "Seats");
  const decks = [...new Set(offer.seats.map(deck))];
  const chosen = offer.seats.find((s) => s.seat === seat);
  return (
    <div className="border-t border-line bg-mist p-4">
      <h4 className="text-lg font-bold">Choose your seat</h4>
      <div className="mt-3 flex flex-wrap gap-4">
        {decks.map((name) => (
          <div key={name} className="rounded-xl rounded-r-3xl border-2 border-ink/70 bg-white p-3 pr-6">
            <p className="text-sm text-soft">{name}</p>
            {["window", "aisle"].map((row) => {
              const seats = offer.seats.filter((s) => deck(s) === name && s.type === row);
              return seats.length > 0 && (
                <div key={row} className="mt-2 flex items-center gap-2">
                  <span className="w-14 text-sm text-soft">{row === "window" ? "Window" : "Aisle"}</span>
                  {seats.map((s) => (
                    <button key={s.seat} type="button" disabled={!s.free || busy} aria-pressed={seat === s.seat} onClick={() => setSeat(s.seat)}
                      aria-label={`Seat ${s.seat}, ${row}${s.free ? "" : ", taken"}`}
                      className={`h-11 w-19 rounded-md border-2 font-bold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-petrol disabled:cursor-not-allowed
                        ${!s.free ? "border-line bg-line text-soft line-through" : seat === s.seat ? "border-ink bg-plate" : "border-petrol/60 bg-white hover:bg-mist"}`}>
                      {s.seat}
                    </button>
                  ))}
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button disabled={busy} onClick={() => onAnswer(true, seat)} className="h-12 rounded-lg bg-petrol px-6 font-semibold text-white hover:bg-petrol-dark disabled:opacity-60">
          Hold seat {seat}
        </button>
        <button disabled={busy} onClick={() => onAnswer(false, seat)} className="h-12 rounded-lg border-2 border-line bg-white px-5 font-semibold hover:border-soft">No thanks</button>
        <p className="text-[15px] text-soft">{seat === offer.seat ? "BusBuddy’s suggestion" : "Your choice"}{chosen ? `, ${chosen.type} seat` : ""}</p>
      </div>
    </div>
  );
}
