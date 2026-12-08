"""Build 4: the Build 3 graph, but every tool comes from the MCP servers.

Same shape as Build 3:
    router -> planner -> lookup -> agent <-> tools -> critic -> approve -> book -> notify

What changed:
  - The tools come in as a dict from open_tools(), so build(tools) takes them.
  - The nodes that USE tools (lookup, agent, book, notify) are async and get the
    tools as their first argument. build() fills that in with functools.partial.
  - lookup runs the reads with asyncio.gather instead of a thread pool.
Everything else (router, planner, critic, approve, the edges) is imported from Build 3.
"""
import asyncio
import json
import time
from functools import partial
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition
from pydantic import Field

from build3_graph.graph import (State, after_approve, after_book, after_critic, after_router,
                                agent_prompt, approve, critic, declined, give_up, llm, planner,
                                router)
from build4_graph_mcp.mcp_tools import call
from busbuddy import db
from busbuddy.config import USER_PHONE

Day = Annotated[str, Field(description="The travel day in the user's words, e.g. 'this Friday', or YYYY-MM-DD")]


def read_tools(tools: dict) -> list:
    """The three tools the model may use.

    The MCP search_buses shows ac, sleeper and max_price to the model, and a 7B
    model fills them in with guesses. So the model gets a small wrapper instead:
    same name, no filter arguments, and the filters come from the state.
    """
    mcp_search = tools["search_buses"]

    @tool
    async def search_buses(from_city: str, to_city: str, date: Day,
                           filters: Annotated[dict, InjectedState("filters")]) -> list[dict]:
        """Find buses between two cities on one day. The app adds the user's AC, sleeper and
        budget filters itself. Returns bus_id, operator, departs, ac, sleeper, price in rupees,
        rating and the exact date. Returns [] when nothing matches."""
        return await call(mcp_search, {"from_city": from_city, "to_city": to_city,
                                       "date": date, **filters})

    return [search_buses, tools["get_reviews"], tools["get_seat_layout"]]


# ---------- the nodes that use tools ----------

async def lookup(tools: dict, state: State) -> dict:
    """Search once, then read reviews and seats of every bus found, all at the same time."""
    trip = state["trip"]
    if not all(trip.values()):               # the router missed a city or the day:
        return {}                            # the agent will search by itself
    start = time.perf_counter()
    try:
        buses = await call(tools["search_buses"], {"from_city": trip["from_city"], "to_city": trip["to_city"],
                                                   "date": trip["date_text"], **state["filters"]})
    except ValueError:
        return {}
    search = {"id": "lookup-search", "name": "search_buses",
              "args": {"from_city": trip["from_city"], "to_city": trip["to_city"], "date": trip["date_text"]}}
    reads = []
    for bus in buses:
        reads.append({"id": f"lookup-reviews-{bus['bus_id']}", "name": "get_reviews",
                      "args": {"bus_id": bus["bus_id"]}})
        reads.append({"id": f"lookup-seats-{bus['bus_id']}", "name": "get_seat_layout",
                      "args": {"bus_id": bus["bus_id"], "date": bus["date"]}})

    # A tool given a whole tool call answers with a ToolMessage (status="error" on failure).
    # gather starts them all, then waits for all: reads only, so the order does not matter.
    results = await asyncio.gather(*(tools[r["name"]].ainvoke({**r, "type": "tool_call"}) for r in reads))

    messages = [AIMessage("", tool_calls=[search] + reads),
                ToolMessage(json.dumps(buses), tool_call_id="lookup-search", name="search_buses"),
                *results]
    return {"messages": messages, "lookup_seconds": round(time.perf_counter() - start, 1)}


async def agent(tools: dict, state: State) -> dict:
    reply = await llm.bind_tools(read_tools(tools)).ainvoke(
        [SystemMessage(agent_prompt(state["plan"]))] + state["messages"])
    return {"messages": [reply]}


async def book(tools: dict, state: State) -> dict:
    """Plain code: no model. Runs only after ACCEPT and the user's yes."""
    c = state["choice"]
    hold = await call(tools["hold_seat"], {"bus_id": c["bus_id"], "date": c["date"], "seat": c["seat"]})
    if not hold["ok"]:                       # someone was faster: replan, do not crash
        return {"hold_id": "", "revisions": state["revisions"] + 1,
                "messages": [HumanMessage(f"Seat {c['seat']} on {c['bus_id']} was just taken. "
                                          "Call get_seat_layout again and choose another free seat.")]}
    link = await call(tools["create_payment_link"], {"hold_id": hold["hold_id"]})
    bus = next(b for b in db.load()["buses"] if b["bus_id"] == c["bus_id"])   # read-only facts
    summary = (f"Held seat {hold['seat']} on {bus['operator']} {bus['bus_id']}, "
               f"{hold['date']} at {bus['departs']}, {hold['price']} rupees. "
               f"Hold {hold['hold_id']} (15 minutes). Pay here: {link['url']}")
    return {"hold_id": hold["hold_id"], "messages": [AIMessage(summary)]}


async def notify(tools: dict, state: State) -> dict:
    """Plain code: send the summary to the user's own phone, through the WhatsApp server."""
    if state["hold_id"]:
        await call(tools["send_whatsapp"], {"phone": USER_PHONE, "message": state["messages"][-1].content})
    return {}


def build(tools: dict):
    """The same graph as Build 3. partial(lookup, tools) is lookup with tools already filled in."""
    g = StateGraph(State)
    g.add_node("router", router)                 # sync nodes from Build 3 still work:
    g.add_node("planner", planner)               # LangGraph runs them in a thread
    g.add_node("lookup", partial(lookup, tools))
    g.add_node("agent", partial(agent, tools))
    g.add_node("tools", ToolNode(read_tools(tools), handle_tool_errors=True))
    g.add_node("critic", critic)
    g.add_node("approve", approve)
    g.add_node("declined", declined)
    g.add_node("book", partial(book, tools))
    g.add_node("notify", partial(notify, tools))
    g.add_node("give_up", give_up)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", after_router, ["planner", END])
    g.add_edge("planner", "lookup")
    g.add_edge("lookup", "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "critic"})
    g.add_edge("tools", "agent")
    g.add_conditional_edges("critic", after_critic, ["approve", "agent", "give_up"])
    g.add_conditional_edges("approve", after_approve, ["book", "declined"])
    g.add_conditional_edges("book", after_book, ["notify", "agent", "give_up"])
    g.add_edge("notify", END)
    g.add_edge("declined", END)
    g.add_edge("give_up", END)
    return g.compile(checkpointer=InMemorySaver())