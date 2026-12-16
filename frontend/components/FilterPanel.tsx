import { type Bus, rupees } from "@/lib/agent";
import { type Filters, NO_FILTERS, TIMES } from "@/lib/filters";

type Props = { buses: Bus[]; filters: Filters; onChange: (filters: Filters) => void };
type ListKey = "times" | "cooling" | "kinds" | "operators";

export function FilterPanel({ buses, filters, onChange }: Props) {
  const prices = buses.map((b) => b.price);
  const low = Math.min(...prices);
  const high = Math.max(...prices);
  const operators = [...new Set(buses.map((b) => b.operator))].sort();

  function group(title: string, key: ListKey, options: { id: string; label: string; note?: string }[]) {
    return (
      <fieldset className="border-t border-line pt-4">
        <legend className="float-left mb-1.5 w-full font-semibold">{title}</legend>
        <div className="clear-both max-h-56 overflow-y-auto">
          {options.map((o) => (
            <label key={o.id} className="flex cursor-pointer items-start gap-2.5 py-1.5 text-[15px] leading-snug">
              <input type="checkbox" checked={filters[key].includes(o.id)} className="mt-0.5 size-4.5 shrink-0 accent-petrol"
                onChange={(e) => onChange({ ...filters, [key]: e.target.checked ? [...filters[key], o.id] : filters[key].filter((x) => x !== o.id) })} />
              <span className="wrap-anywhere">{o.label}{o.note && <span className="block text-sm text-soft">{o.note}</span>}</span>
            </label>
          ))}
        </div>
      </fieldset>
    );
  }

  return (
    <div className="space-y-4 rounded-xl bg-white p-4">
      <div className="flex items-baseline justify-between">
        <h2 className="text-xl font-bold">Filters</h2>
        <button onClick={() => onChange(NO_FILTERS)} className="text-[15px] text-petrol underline underline-offset-4">Clear all</button>
      </div>
      {group("Leaving", "times", TIMES.map((t) => ({ id: t.id, label: t.label, note: t.hours })))}
      {group("Cooling", "cooling", [{ id: "AC", label: "AC" }, { id: "Non-AC", label: "Non-AC" }])}
      {group("Seat type", "kinds", [{ id: "Sleeper", label: "Sleeper" }, { id: "Seater", label: "Seater" }])}
      {high > low && (
        <div className="border-t border-line pt-4">
          <label htmlFor="price" className="flex justify-between font-semibold">
            Fare <span className="font-normal text-soft">up to {rupees(Math.min(filters.maxPrice ?? high, high))}</span>
          </label>
          <input id="price" type="range" min={low} max={high} value={Math.min(filters.maxPrice ?? high, high)} className="mt-2 w-full accent-petrol"
            onChange={(e) => onChange({ ...filters, maxPrice: Number(e.target.value) >= high ? null : Number(e.target.value) })} />
        </div>
      )}
      {operators.length > 1 && group("Bus company", "operators", operators.map((o) => ({ id: o, label: o })))}
    </div>
  );
}
