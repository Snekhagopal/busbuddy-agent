"""Run Build 5 (the team) and print what the manager and each worker did.

    python -m build5_team.run "Book me a bus ..."
    python -m build5_team.run --taken "Book me a bus ..."
At the end it prints how many model calls and seconds the booking took.
"""
import asyncio
import sys
import time

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.types import Command

from build4_graph_mcp.mcp_tools import call, open_tools
from build4_graph_mcp.run import show as show_build4
from build5_team.graph import START_STATE, build
from busbuddy import db


class CallCounter(BaseCallbackHandler):
    """LangChain calls this every time a chat model starts: we just count."""
    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1


def show(node: str, update: dict) -> None:
    if node == "manager":
        print(f"[manager] -> {update['worker']}: {update.get('task', '')}")
    elif node in ("search", "quality", "seat"):
        for m in update.get("evidence", []):
            for c in getattr(m, "tool_calls", []):
                print(f"   ({node} calls {c['name']} {c['args']})")
        print(f"[{node}] {update['messages'][-1].content[:300]}")
    else:
        show_build4(node, update)


async def run(build, start_state: dict, user_text: str, taken: bool = False,
              ask=input, show=show) -> tuple[int, float]:
    """Run one booking with any graph builder. Returns (model calls, seconds)."""
    db.reset()
    counter = CallCounter()
    start = time.perf_counter()
    async with open_tools() as tools:
        app = build(tools)
        config = {"configurable": {"thread_id": "demo-1"}, "callbacks": [counter],
                  "recursion_limit": 60}
        next_input = {**start_state, "messages": [("user", user_text)]}
        while True:
            async for step in app.astream(next_input, config, stream_mode="updates"):
                for node, update in step.items():
                    if node != "__interrupt__":
                        show(node, update or {})
            paused = await app.aget_state(config)
            if not paused.interrupts:
                break
            answer = ask(f"\n{paused.interrupts[0].value['question']} [y/n] ").strip().lower() == "y"
            if answer and taken:
                c = paused.values["choice"]
                other = await call(tools["hold_seat"], {"bus_id": c["bus_id"], "date": c["date"], "seat": c["seat"]})
                print(f"[other customer] took {c['bus_id']} {c['seat']} ({other['hold_id']})")
                taken = False
            next_input = Command(resume=answer)
        print("\n" + (await app.aget_state(config)).values["messages"][-1].content)
    # +1: the router calls Ollama directly, not through LangChain, so the counter misses it
    return counter.calls + 1, round(time.perf_counter() - start)


if __name__ == "__main__":
    args = sys.argv[1:]
    taken = "--taken" in args
    if taken:
        args.remove("--taken")
    calls, seconds = asyncio.run(run(build, START_STATE, " ".join(args), taken))
    print(f"\n[cost] {calls} model calls, {seconds}s")