"""Run Build 3 and print one line per node as it finishes.

The graph pauses at `approve` and asks you y/n. With --taken, another customer
takes your seat while you decide, so you can watch the agent replan.
"""
import json
import sys

from langgraph.types import Command

from build3_graph.graph import START_STATE, build
from busbuddy import db, tools
from busbuddy.trace import BudgetExceeded, Tracer, run_trace


def show(node: str, update: dict) -> None:
    """Print what one node did, in one or two short lines."""
    if node == "router":
        print(f"[router] {update['route']} {update.get('filters', '')}")
    elif node == "planner":
        print(f"[planner] {update['plan']}")
    elif node == "lookup":
        reads = update.get("messages", [])[2:]        # skip the tool-call list and the search
        print(f"[lookup] {len(reads)} reads in parallel, {update.get('lookup_seconds', 0)}s")
    elif node == "agent":
        msg = update["messages"][-1]
        for call in msg.tool_calls:
            print(f"[agent] calls {call['name']} {json.dumps(call['args'])}")
        if not msg.tool_calls:
            print(f"[agent] {msg.content.strip()[-120:]}")
    elif node == "tools":
        for m in update["messages"]:
            print(f"[tools] {m.name} -> {m.content[:120]}")
    elif node == "critic":
        print(f"[critic] {update['verdict']} {update.get('choice')}"
              + (f" | {update['messages'][-1].content}" if update.get("messages") else ""))
    elif node == "book" and not update.get("hold_id"):
        print(f"[book] FAILED: {update['messages'][-1].content}")
    else:
        print(f"[{node}] done")


def main(user_text: str, taken: bool, trace_id: str) -> None:
    db.reset()
    app = build()
    config = {"configurable": {"thread_id": "demo-1"},
              "callbacks": [Tracer(trace_id)]}           # Stage 10: LangGraph reports every step
    next_input = {**START_STATE, "messages": [("user", user_text)]}

    while True:
        for step in app.stream(next_input, config, stream_mode="updates"):
            for node, update in step.items():    # one dict per finished node
                if node != "__interrupt__":
                    show(node, update or {})
        paused = app.get_state(config)           # the checkpointer saved the state here
        if not paused.interrupts:
            break
        question = paused.interrupts[0].value["question"]
        answer = input(f"\n{question} [y/n] ").strip().lower() == "y"
        if answer and taken:                     # while you decided, someone else took it
            c = paused.values["choice"]
            other = tools.hold_seat(c["bus_id"], c["date"], c["seat"])
            print(f"[other customer] took {c['bus_id']} {c['seat']} ({other['hold_id']})")
            taken = False                        # only once
        next_input = Command(resume=answer)      # same config = same thread: continue, not restart

    print("\n" + app.get_state(config).values["messages"][-1].content)


if __name__ == "__main__":
    args = sys.argv[1:]
    taken = "--taken" in args                    # simulate a faster customer
    if taken:
        args.remove("--taken")
    text = " ".join(args)
    try:
        with run_trace("build3", text) as trace_id:
            main(text, taken, trace_id)
    except BudgetExceeded as e:
        print(f"\nStopped: {e}")
    print(f"\n[trace] python -m busbuddy.report {trace_id}")