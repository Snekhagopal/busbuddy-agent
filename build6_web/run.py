"""Run Build 6: live buses from the web.

    python -m build6_web.run "Chennai to Madurai tomorrow night, AC sleeper under 1000"
"""
import asyncio
import sys

from build4_graph_mcp.mcp_tools import open_tools
from build6_web.graph import WEB_SERVERS, WEB_START_STATE, build
from busbuddy.trace import BudgetExceeded, Tracer, run_trace


async def main(user_text: str, trace_id: str) -> None:
    async with open_tools(WEB_SERVERS) as tools:
        app = build(tools)
        config = {"configurable": {"thread_id": trace_id}, "callbacks": [Tracer(trace_id)]}
        async for step in app.astream({**WEB_START_STATE, "messages": [("user", user_text)]},
                                      config, stream_mode="updates"):
            for node, update in step.items():
                if node == "router":
                    print(f"[router] {update['route']} {update.get('trip', '')} {update.get('filters', '')}")
                elif node == "web_search" and update.get("results"):
                    r = update["results"]
                    print(f"[web_search] {r['pages_read']} pages, {r['found']} buses, {r['fits']} fit")
                elif node == "choose":
                    print(f"[choose] {update['pick'] or 'nothing fits'}")
        print("\n" + (await app.aget_state(config)).values["messages"][-1].content)


if __name__ == "__main__":
    text = " ".join(sys.argv[1:])
    try:
        with run_trace("build6", text) as trace_id:
            asyncio.run(main(text, trace_id))
    except BudgetExceeded as e:
        print(f"\nStopped: {e}")
    print(f"\n[trace] python -m busbuddy.report {trace_id}")
