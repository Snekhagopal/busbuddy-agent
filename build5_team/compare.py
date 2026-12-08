"""Book the same trip with Build 4 (one agent) and Build 5 (a team), answering yes,
and print a small table: model calls and seconds.

    python -m build5_team.compare
"""
import asyncio

from build3_graph.graph import START_STATE as BUILD4_START   # Build 4 uses Build 3's state
from build4_graph_mcp.graph import build as build4
from build5_team.graph import START_STATE as BUILD5_START, build as build5
from build5_team.run import run

REQUEST = ("Book me a bus from Chennai to Bangalore this Friday night. "
           "AC sleeper, under 1200 rupees, window seat.")


def yes(question: str) -> str:
    print(question + "y")
    return "y"


def quiet(node: str, update: dict) -> None:
    print(f"  {node}")


async def main():
    rows = []
    for name, build, start in [("Build 4: one agent", build4, BUILD4_START),
                               ("Build 5: team", build5, BUILD5_START)]:
        print(f"===== {name}")
        calls, seconds = await run(build, start, REQUEST, ask=yes, show=quiet)
        rows.append((name, calls, seconds))
    print("\n| Build | Model calls | Seconds |\n|---|---|---|")
    for name, calls, seconds in rows:
        print(f"| {name} | {calls} | {seconds} |")


if __name__ == "__main__":
    asyncio.run(main())