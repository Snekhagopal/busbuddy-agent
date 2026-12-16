const base = { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true } as const;

export const Berth = () => (<svg {...base} className="size-6"><path d="M3 6v13M3 15h18v4M21 15v-2a3 3 0 0 0-3-3h-7v5" /><circle cx="7" cy="11" r="2" /></svg>);
export const Chair = () => (<svg {...base} className="size-6"><path d="M7 4h3l2 9h6a2 2 0 0 1 2 2v1H9a2 2 0 0 1-2-1.6L5.500 6A1.600 1.600 0 0 1 7 4ZM10 16v4M18 16v4" /></svg>);
export const Star = () => (<svg viewBox="0 0 24 24" fill="currentColor" className="size-3.5" aria-hidden><path d="m12 2 3 6.600 7 .8-5.200 4.800 1.400 7L12 17.700 5.800 21.200l1.400-7L2 9.400l7-.8z" /></svg>);
export const Swap = () => (<svg {...base} className="size-5"><path d="M7 4 3 8l4 4M3 8h14M17 12l4 4-4 4M21 16H7" /></svg>);
export const Tick = () => (<svg {...base} strokeWidth={2.6} className="mt-1 size-4 shrink-0"><path d="m5 12.500 4.500 4.500L19 7.500" /></svg>);

/** The agent's face: the front of a bus. The headlights blink while it works. */
export function BusFace({ working = false }: { working?: boolean }) {
  const light = working ? "motion-safe:animate-pulse" : "";
  return (
    <svg viewBox="0 0 48 48" className="size-12 shrink-0" aria-hidden>
      <path d="M3 18v9M45 18v9" stroke="#0a3d4c" strokeWidth="4" strokeLinecap="round" />
      <rect x="7" y="4" width="34" height="37" rx="8" fill="#ffcc1a" />
      <rect x="15" y="7" width="18" height="4" rx="2" fill="#12262d" />
      <rect x="11" y="14" width="26" height="14" rx="4" fill="#12262d" />
      <circle cx="19" cy="20" r="2.200" fill="#fff" /><circle cx="29" cy="20" r="2.200" fill="#fff" />
      <path d="M20 24.500q4 2.500 8 0" stroke="#fff" strokeWidth="1.800" fill="none" strokeLinecap="round" />
      <circle className={light} cx="14" cy="34" r="3" fill="#fff" /><circle className={light} cx="34" cy="34" r="3" fill="#fff" />
      <path d="M20 35h8" stroke="#12262d" strokeWidth="2" strokeLinecap="round" />
      <rect x="11" y="40" width="7" height="5" rx="2" fill="#12262d" /><rect x="30" y="40" width="7" height="5" rx="2" fill="#12262d" />
    </svg>
  );
}
