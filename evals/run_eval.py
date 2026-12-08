"""Run the golden set against Build 4 and print a score table.

    python -m evals.run_eval --k 1                 # quick: each case once
    caffeinate -i python -m evals.run_eval --k 3   # pass^3, and the Mac stays awake
    python -m evals.run_eval --k 1 --only main low_budget --no-judge

Every case runs on a fresh db.json and a new thread. Approvals are answered yes.
The result is saved in evals/results/, and compared with the last saved result.
"""
import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

from langchain_core.messages import ToolMessage
from langgraph.types import Command

from build3_graph.graph import START_STATE, tool_calls_that_worked
from build4_graph_mcp.graph import build
from build4_graph_mcp.mcp_tools import call, open_tools
from busbuddy import db
from busbuddy.config import MODEL
from evals.grade import code_checks, pass_k, trajectory_checks
from evals.judge import judge, judge_passed

HERE = Path(__file__).parent
TODAY = "2026-12-06"            # a Sunday: "this Friday" is always 2026-12-11, so runs compare
CASE_TIMEOUT = 600              # seconds; a stuck run fails instead of hanging the whole eval


def load_cases() -> list[dict]:
    return [json.loads(line) for line in (HERE / "cases.jsonl").read_text().splitlines() if line.strip()]


async def run_case(case: dict, tools: dict, thread_id: str) -> dict:
    """Book once, headless. Returns what the grader needs."""
    db.reset()
    app = build(tools)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    next_input = {**START_STATE, "messages": [("user", case["input"])]}
    other_hold = None
    while True:
        async for _ in app.astream(next_input, config, stream_mode="updates"):
            pass
        paused = await app.aget_state(config)
        if not paused.interrupts:
            break
        if case.get("take_during_approval") and other_hold is None:   # another customer is faster
            c = paused.values["choice"]
            other = await call(tools["hold_seat"], {"bus_id": c["bus_id"], "date": c["date"], "seat": c["seat"]})
            other_hold = other.get("hold_id")
        next_input = Command(resume=True)                           # the user says yes

    state = (await app.aget_state(config)).values
    data = db.load()
    messages = state["messages"]
    return {"route": state["route"],
            "reply": messages[-1].content,
            "trajectory": [[name, args] for name, args in tool_calls_that_worked(messages)],
            "tool_results": [f"{m.name}: {' '.join(m.text.split())[:300]}"
                             for m in messages if isinstance(m, ToolMessage)],
            "holds": [{"hold_id": h, **v} for h, v in data["holds"].items() if h != other_hold],
            "whatsapp": data["messages"],
            "max_price": state["filters"]["max_price"]}


def grade(case: dict, run: dict, use_judge: bool) -> dict:
    code, trajectory = code_checks(case, run), trajectory_checks(run)
    verdict = None
    if use_judge and run["route"] == "new_booking":                 # fixed replies need no judge
        verdict = judge(case["input"], run)
    return {"code": code, "trajectory": trajectory,
            "judge": None if verdict is None else verdict.model_dump(),
            "judge_ok": None if verdict is None else judge_passed(verdict),
            "passed": not code and not trajectory}                  # the judge is shown, not scored


def fraction(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{sum(values)}/{len(values)}" if values else "-"


def print_table(rows: list[dict], k: int) -> None:
    print(f"\n| case | code | trajectory | judge | pass^{k} |\n|---|---|---|---|---|")
    for r in rows:
        runs = r["runs"]
        print(f"| {r['id']} | {fraction([not x['code'] for x in runs])} "
              f"| {fraction([not x['trajectory'] for x in runs])} "
              f"| {fraction([x['judge_ok'] for x in runs])} | {'PASS' if r['pass_k'] else 'FAIL'} |")
    print(f"\npass^{k}: {sum(r['pass_k'] for r in rows)}/{len(rows)}")


def compare_with_last(rows: list[dict]) -> None:
    """Regression check: which cases changed since the last saved result?"""
    saved = sorted((HERE / "results").glob("*.json"))
    if not saved:
        return
    before = {r["id"]: r["pass_k"] for r in json.loads(saved[-1].read_text())["rows"]}
    for r in rows:
        if r["id"] in before and before[r["id"]] != r["pass_k"]:
            change = "now PASSES" if r["pass_k"] else "now FAILS (regression)"
            print(f"  {r['id']}: {change}  (compared with {saved[-1].name})")


async def main(k: int, only: list[str], use_judge: bool) -> None:
    os.environ["BUSBUDDY_TODAY"] = TODAY        # set before the servers start: they copy the env
    cases = [c for c in load_cases() if not only or c["id"] in only]
    rows = []
    async with open_tools() as tools:
        for case in cases:
            runs = []
            for i in range(k):
                start = time.perf_counter()
                try:
                    run = await asyncio.wait_for(run_case(case, tools, f"{case['id']}-{i}"), CASE_TIMEOUT)
                    result = {**grade(case, run, use_judge), "reply": run["reply"],
                              "steps": run["trajectory"], "holds": run["holds"]}
                except Exception as e:                                # a crash is a failed run
                    result = {"code": [f"crashed: {type(e).__name__}: {e}"], "trajectory": [],
                              "judge": None, "judge_ok": None, "passed": False}
                result["seconds"] = round(time.perf_counter() - start)
                runs.append(result)
                problems = result["code"] + result["trajectory"]
                print(f"{case['id']} run {i + 1}/{k}: {'ok' if result['passed'] else 'FAIL'} "
                      f"({result['seconds']}s) {'; '.join(problems)}", flush=True)
            rows.append({"id": case["id"], "runs": runs, "pass_k": pass_k([r["passed"] for r in runs])})

    print_table(rows, k)
    compare_with_last(rows)
    out = HERE / "results" / f"{datetime.now():%Y-%m-%d_%H%M}.json"
    out.write_text(json.dumps({"model": MODEL, "k": k, "rows": rows}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=1, help="runs per case; 3 for pass^3")
    parser.add_argument("--only", nargs="*", default=[], help="case ids to run")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge (faster)")
    a = parser.parse_args()
    asyncio.run(main(a.k, a.only, not a.no_judge))