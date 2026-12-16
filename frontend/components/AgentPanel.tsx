"use client";

import { useState } from "react";
import { type Bus, type Mode, type Offer, type Wishes, busType, rupees } from "@/lib/agent";
import { reasons, wishWords } from "@/lib/filters";
import { BusFace, Tick } from "./Icons";

const DONE: Record<string, string> = {
  router: "Understood your request", web_search: "Compared the buses that fit", choose: "Picked the best one", check_named: "Checked the route",
  planner: "Made a plan", lookup: "Read every review and seat map", agent: "Compared the buses", tools: "Looked up more details",
  critic: "Double-checked the choice", approve: "Got your answer", book: "Held the seat", notify: "Wrote your ticket message",
};
const NEXT: Record<Mode, Record<string, string>> = {
  live: { "": "Understanding what you want", router: "Comparing the buses", web_search: "Choosing the best one for you", choose: "Finishing up" },
  demo: {
    "": "Understanding what you want", router: "Planning", check_named: "Planning", planner: "Reading reviews and seats", lookup: "Comparing the buses",
    tools: "Comparing the buses", agent: "Double-checking the choice", critic: "Trying again", approve: "Holding your seat", book: "Writing your ticket",
  },
};

type Props = {
  mode: Mode; busy: boolean; asked: string; listed: number | null; steps: { node: string; detail: string }[]; wishes?: Wishes; fits: number | null;
  pick?: Bus; fitting: Bus[]; offer?: Offer; holdId: string; text: string; error: string; stopped: boolean;
  onStop: () => void; onFollowUp: (text: string) => void;
};

export function AgentPanel(p: Props) {
  const [more, setMore] = useState("");
  const steps = p.steps.filter((s) => s.node in DONE);
  const words = p.wishes ? wishWords(p.wishes) : [];
  const payLink = p.text.match(/https:\/\/\S+/)?.[0];
  const now = p.listed === null && !p.steps.length ? "Searching the buses" : (NEXT[p.mode][p.steps.at(-1)?.node ?? ""] ?? "Finishing up");
  return (
    <section aria-label="BusBuddy, your agent" className="overflow-hidden rounded-xl bg-white">
      <div className="flex items-center gap-3 bg-petrol-dark p-4 text-white">
        <BusFace working={p.busy} />
        <div className="flex-1">
          <h2 className="text-lg font-bold leading-tight">BusBuddy</h2>
          <p role="status" className="text-[15px] leading-snug text-white/85">
            {p.busy ? `${now}…` : p.stopped ? "Stopped" : p.error ? "Something went wrong" : p.holdId ? "Your seat is held" : p.offer ? "Is this seat OK?" : p.pick ? "Here’s my pick" : "Done"}
          </p>
        </div>
        {p.busy && (
          <button type="button" onClick={p.onStop} className="rounded-lg border-2 border-white/60 px-3 py-1.5 font-semibold hover:bg-white/12 focus-visible:outline-2 focus-visible:outline-plate">
            Stop
          </button>
        )}
      </div>

      <div className="space-y-4 p-4">
        <p className="ml-6 rounded-xl rounded-tr-sm bg-mist px-3.5 py-2.5 wrap-anywhere">{p.asked}</p>

        {p.wishes && (
          <div>
            <p className="text-[15px] text-soft">{words.length ? "I understood" : "No special wishes, so I’m looking at everything."}</p>
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {words.map((w) => <span key={w} className="rounded-md bg-plate/35 px-2.5 py-1 text-[15px] font-semibold">{w}</span>)}
            </div>
          </div>
        )}

        {p.pick && !p.holdId && (
          <div>
            <p className="text-lg leading-snug">
              I’d take the <strong>{p.pick.departs}</strong> by <strong className="wrap-anywhere">{p.pick.operator}</strong>. {busType(p.pick)}, {rupees(p.pick.price)}.
            </p>
            <ul className="mt-2 space-y-1.5 text-[15px]">
              {reasons(p.pick, p.fitting).map((r) => <li key={r} className="flex gap-2"><span className="text-good"><Tick /></span><span className="wrap-anywhere">{r}</span></li>)}
            </ul>
          </div>
        )}
        {p.holdId && (
          <div className="space-y-3">
            <p className="text-lg leading-snug">Done. Hold <strong>{p.holdId}</strong> lasts 15 minutes.</p>
            <div className="rounded-lg border border-line px-3 py-2.5">
              <p className="text-sm text-soft">Payment link</p>
              <p className="font-semibold wrap-anywhere">{payLink}</p>
            </div>
            <div className="rounded-lg bg-[#dcf8c6] px-3 py-2.5">
              <p className="text-sm text-[#3d5a35]">WhatsApp message</p>
              <p className="text-[15px] wrap-anywhere">{p.text}</p>
            </div>
            <p className="text-sm text-soft">Simulated: no money moves and no message really leaves this computer.</p>
          </div>
        )}
        {p.fits === 0 && !p.busy && <p className="text-lg leading-snug">No bus fits all of that. Clear a filter to see the others, or tell me what to change.</p>}
        {p.text && !p.holdId && !p.pick && p.fits !== 0 && <p className="whitespace-pre-line wrap-anywhere">{p.text}</p>}
        {p.busy && <p className="text-[15px] text-soft">The model runs on this computer, so this can take a minute or two. You can stop it or ask something else.</p>}
        {p.stopped && !p.busy && <p className="leading-snug">Stopped. Change your search, or tell me what you want instead.</p>}
        {p.error && <p role="alert" className="rounded-lg border-2 border-alert px-3 py-2 wrap-anywhere">{p.error}</p>}

        {steps.length > 0 && (
          <details className="text-[15px]">
            <summary className="cursor-pointer text-soft">How I got here</summary>
            <ol className="mt-2 space-y-2 border-l-2 border-line pl-3">
              {steps.map((s, i) => <li key={i}><span className="font-semibold">{DONE[s.node]}</span><span className="block whitespace-pre-wrap text-soft wrap-anywhere">{s.detail}</span></li>)}
            </ol>
          </details>
        )}

        <form className="flex gap-2 border-t border-line pt-4" onSubmit={(e) => { e.preventDefault(); if (more.trim()) { p.onFollowUp(more.trim()); setMore(""); } }}>
          <input aria-label="Ask for a change" value={more} maxLength={300} onChange={(e) => setMore(e.target.value)} placeholder="Something cheaper?"
            className="h-11 min-w-0 flex-1 rounded-lg border border-line px-3 placeholder:text-soft/80 focus:outline-2 focus:outline-petrol" />
          <button className="rounded-lg bg-petrol px-4 font-semibold text-white hover:bg-petrol-dark">Ask</button>
        </form>
      </div>
    </section>
  );
}
