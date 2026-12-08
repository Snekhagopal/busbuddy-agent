"""Run Build 4: same as Build 3, but async, with the tools served over MCP.

    python -m build4_graph_mcp.run "Book me a bus ..."
    python -m build4_graph_mcp.run --taken "Book me a bus ..."
"""
import asyncio
import sys

from langgraph.types import Command

from build3_graph.graph import START_STATE
from build3_graph.run import show as show_build3
from build4_graph_mcp.graph import build
from build4_graph_mcp.mcp_tools import call, open_tools
from busbuddy import db
from busbuddy.trace import BudgetExceeded, Tracer, run_trace


def show(node: str, update: dict) -> None:
    if node == "tools":          # MCP results are pretty JSON text blocks: .text joins them,
        for m in update["messages"]:                          # split() squeezes it onto one line
            print(f"[tools] {m.name} -> {' '.join(m.text.split())[:120]}")
    else:
        show_build3(node, update)


async def main(user_text: str, taken: bool, trace_id: str) -> None:
    db.reset()
    async with open_tools() as tools:            # starts the 3 servers; stops them at the end
        print(f"[mcp] {len(tools)} tools: {', '.join(sorted(tools))}")
        app = build(tools)
        config = {"configurable": {"thread_id": "demo-1"},
                  "callbacks": [Tracer(trace_id)]}       # Stage 10: LangGraph reports every step
        next_input = {**START_STATE, "messages": [("user", user_text)]}

        while True:
            async for step in app.astream(next_input, config, stream_mode="updates"):
                for node, update in step.items():
                    if node != "__interrupt__":
                        show(node, update or {})
            paused = await app.aget_state(config)
            if not paused.interrupts:
                break
            question = paused.interrupts[0].value["question"]
            answer = input(f"\n{question} [y/n] ").strip().lower() == "y"
            if answer and taken:                 # another customer, through the same server
                c = paused.values["choice"]
                other = await call(tools["hold_seat"], {"bus_id": c["bus_id"], "date": c["date"], "seat": c["seat"]})
                print(f"[other customer] took {c['bus_id']} {c['seat']} ({other['hold_id']})")
                taken = False
            next_input = Command(resume=answer)

        print("\n" + (await app.aget_state(config)).values["messages"][-1].content)


if __name__ == "__main__":
    args = sys.argv[1:]
    taken = "--taken" in args
    if taken:
        args.remove("--taken")
    text = " ".join(args)
    try:
        with run_trace("build4", text) as trace_id:      # Stage 10: one trace file per run
            asyncio.run(main(text, taken, trace_id))
    except BudgetExceeded as e:
        print(f"\nStopped: {e}")
    print(f"\n[trace] python -m busbuddy.report {trace_id}")