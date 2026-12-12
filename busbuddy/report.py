"""Read traces/ back and print what happened.

    python -m busbuddy.report <trace_id>    # one run: a timeline, then the totals
    python -m busbuddy.report --last        # the newest run
    python -m busbuddy.report --all         # one row per build: averages over every run
"""
import json
import sys
from datetime import datetime

from busbuddy.config import PRICE_PER_MILLION
from busbuddy.trace import traces_dir

INDENT = {"run": "", "node": "", "llm": "    ", "tool": "    ", "guard": "    "}


def load(trace_id: str) -> list[dict]:
    path = traces_dir() / f"{trace_id}.jsonl"
    if not path.exists():
        raise SystemExit(f"No trace {trace_id} in {traces_dir()}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def totals(spans: list[dict]) -> dict:
    """The numbers for one run. A run cut short (Ctrl-C) has no run span: use the other spans."""
    run = next((s for s in spans if s["kind"] == "run"), None)
    llm = [s for s in spans if s["kind"] == "llm"]
    tokens_in = sum(s["tokens_in"] for s in llm)
    tokens_out = sum(s["tokens_out"] for s in llm)
    if run:
        seconds = run["ms"] / 1000
    else:
        seconds = max(s["start"] + s["ms"] / 1000 for s in spans) - min(s["start"] for s in spans)
    return {"build": run["build"] if run else "?",
            "llm_calls": len(llm),
            "tool_calls": sum(s["kind"] == "tool" for s in spans),
            "tool_errors": sum(s["kind"] == "tool" and not s["ok"] for s in spans),
            "guards": sum(s["kind"] == "guard" for s in spans),
            "tokens_in": tokens_in, "tokens_out": tokens_out, "tokens": tokens_in + tokens_out,
            "seconds": round(seconds, 1),
            "cost": (tokens_in + tokens_out) * PRICE_PER_MILLION / 1e6,
            "error": run.get("error") if run else None}             # no run span yet: still running


def describe(s: dict) -> str:
    if s["kind"] == "llm":
        speed = f", {s['tokens_per_s']} tok/s" if s.get("tokens_per_s") else ""
        return f"{s['tokens_in']} in, {s['tokens_out']} out{speed}"
    if s["kind"] == "tool":
        args = json.dumps(s.get("args") or {})[:60]
        return f"{args} {'ok' if s['ok'] else 'ERROR ' + s.get('error', '')[:60]}"
    if s["kind"] == "guard":
        return s["reason"][:90]
    if s.get("stopped"):
        return f"({s['stopped']})"                     # approve pauses with GraphInterrupt
    return ""


def format_one(trace_id: str) -> str:
    """The timeline and the totals of one run, as text. (Stage 11: the UI shows this too.)"""
    spans = load(trace_id)
    run = next((s for s in spans if s["kind"] == "run"), None)
    t0 = min(s["start"] for s in spans)
    lines = []
    if run:
        when = datetime.fromtimestamp(run["start"]).strftime("%Y-%m-%d %H:%M")
        lines.append(f"trace {trace_id}  {run['build']}  {when}\n  {run['input']!r}\n")
    for s in sorted((s for s in spans if s["kind"] != "run"), key=lambda s: (s["start"], -s["ms"])):
        lines.append(f"{s['start'] - t0:7.1f}s {INDENT[s['kind']]}{s['kind']:<5} {s['name']:<14} "
                     f"{s['ms'] / 1000:6.1f}s  {describe(s)}")
    t = totals(spans)
    lines.append(f"\n{t['llm_calls']} LLM calls, {t['tool_calls']} tool calls ({t['tool_errors']} errors), "
                 f"{t['guards']} guard blocks, {t['tokens']:,} tokens ({t['tokens_in']:,} in, "
                 f"{t['tokens_out']:,} out), {t['seconds']}s, ${t['cost']:.4f}")
    if t["error"]:
        lines.append(f"stopped: {t['error']}")
    return "\n".join(lines)


def print_one(trace_id: str) -> None:
    print(format_one(trace_id))


def print_all() -> None:
    """One row per build: the average run. Paste the table into the README."""
    by_build: dict[str, list[dict]] = {}
    for path in sorted(traces_dir().glob("*.jsonl")):
        spans = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if spans and any(s["kind"] == "run" for s in spans):          # finished runs only
            t = totals(spans)
            by_build.setdefault(t["build"], []).append(t)
    print("| Build | Runs | LLM calls | Tool calls | Guard blocks | Tokens | Seconds | Cost |")
    print("|---|---|---|---|---|---|---|---|")
    for build, runs in sorted(by_build.items()):
        avg = lambda key: sum(r[key] for r in runs) / len(runs)
        print(f"| {build} | {len(runs)} | {avg('llm_calls'):.1f} | {avg('tool_calls'):.1f} | "
              f"{avg('guards'):.1f} | {avg('tokens'):,.0f} | {avg('seconds'):.0f} | ${avg('cost'):.4f} |")


def newest() -> str:
    files = sorted(traces_dir().glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit(f"No traces in {traces_dir()} yet: run a build first")
    return files[-1].stem


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "--last"
    if arg == "--all":
        print_all()
    else:
        print_one(newest() if arg == "--last" else arg)