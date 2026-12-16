"use client";

import { useEffect, useState } from "react";
import type { Mode } from "@/lib/agent";
import { Swap } from "./Icons";

export type Search = { from: string; to: string; day: string; wishes: string };
const IDEAS = ["AC sleeper at night", "Cheapest one", "Under ₹800", "Morning, seater"];
const box = "block bg-white px-4 pt-2.5 pb-2 focus-within:outline-3 focus-within:-outline-offset-3 focus-within:outline-petrol";
const small = "block text-sm text-soft";
const input = "w-full bg-transparent text-xl font-semibold text-ink outline-none placeholder:font-normal placeholder:text-soft/70";

const localDay = (plus: number) => {
  const d = new Date();
  d.setDate(d.getDate() + plus);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
};

export function SearchBar({ mode, busy, onSearch }: { mode: Mode; busy: boolean; onSearch: (search: Search) => void }) {
  const [from, setFrom] = useState("Chennai");
  const [to, setTo] = useState("Bangalore");
  const [day, setDay] = useState("");
  const [today, setToday] = useState("");
  const [wishes, setWishes] = useState("");

  useEffect(() => {
    // the page is built ahead of time, so "today" is only known in the browser
    setToday(localDay(0));
    setDay(localDay(1));
  }, []);

  const fixed = mode === "demo"; // the sample buses only run on this route
  return (
    <form aria-label="Find a bus"
      onSubmit={(e) => {
        e.preventDefault();
        onSearch({ from: fixed ? "Chennai" : from.trim(), to: fixed ? "Bangalore" : to.trim(), day, wishes: wishes.trim() });
      }}
      className="overflow-hidden rounded-2xl bg-line shadow-[0_14px_40px_-12px_rgb(10_61_76/0.45)]"
    >
      <div className="grid gap-px md:grid-cols-[1fr_auto_1fr_0.8fr]">
        <label className={box}>
          <span className={small}>From</span>
          <input required maxLength={40} readOnly={fixed} value={fixed ? "Chennai" : from} onChange={(e) => setFrom(e.target.value)} className={input} />
        </label>
        <button type="button" disabled={fixed} aria-label="Swap the two cities" onClick={() => { setFrom(to); setTo(from); }}
          className="hidden bg-white px-4 text-petrol hover:bg-mist focus-visible:outline-3 focus-visible:-outline-offset-3 focus-visible:outline-petrol disabled:opacity-35 md:block">
          <Swap />
        </button>
        <label className={box}>
          <span className={small}>To</span>
          <input required maxLength={40} readOnly={fixed} value={fixed ? "Bangalore" : to} onChange={(e) => setTo(e.target.value)} className={input} />
        </label>
        <label className={box}>
          <span className={small}>Day</span>
          <input type="date" required min={today} value={day} onChange={(e) => setDay(e.target.value)} className={input} />
        </label>
      </div>
      <div className="mt-px grid md:grid-cols-[1fr_auto]">
        <label className={box + " pb-3"}>
          <span className={small}>What matters to you? Say it in your own words</span>
          <input maxLength={400} value={wishes} onChange={(e) => setWishes(e.target.value)} placeholder="AC sleeper at night, under 1000 rupees" className={input} />
        </label>
        <button className="min-h-16 bg-plate px-10 text-xl font-bold text-ink transition-colors hover:bg-[#ffd84d] focus-visible:outline-3 focus-visible:-outline-offset-4 focus-visible:outline-ink disabled:opacity-70">
          {busy ? "Ask again" : "Ask BusBuddy"}
        </button>
      </div>
      <div className="flex flex-wrap items-center gap-2 bg-mist px-4 py-3">
        {IDEAS.map((idea) => (
          <button key={idea} type="button" onClick={() => setWishes(wishes ? `${wishes}, ${idea}` : idea)}
            className="rounded-full border border-line bg-white px-3.5 py-1.5 text-[15px] hover:border-petrol focus-visible:outline-2 focus-visible:outline-petrol">
            {idea}
          </button>
        ))}
      </div>
    </form>
  );
}
