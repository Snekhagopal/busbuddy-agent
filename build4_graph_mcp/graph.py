"""Build 4: the Build 3 graph, but every tool comes from the MCP servers.

Same shape as Build 3:
    router -> planner -> lookup -> agent <-> tools -> critic -> approve -> book -> notify
Stage 9 adds check_named between router and planner, and code checks before the critic.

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
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition
from pydantic import Field

from build3_graph.graph import (State, after_approve, after_book, after_critic, after_router,
                                agent_prompt, approve, critic, declined, planner, read_choice,
                                router)
from build4_graph_mcp.mcp_tools import call
from busbuddy import db
from busbuddy.config import MODEL, NUM_CTX, USER_PHONE, today
from busbuddy.dates import resolve_date
from busbuddy.tools import CITY_NAMES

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


# Stage 9: the seat_taken eval hung for 10+ minutes. Ollama's log showed why: after
# "seat was just taken", 7B kept writing and never stopped (5,600+ tokens at 4 tokens/s).
# A cap on reply length turns "hangs forever" into "one bad reply the critic rejects".
agent_llm = ChatOllama(model=MODEL, temperature=0, num_ctx=NUM_CTX, num_predict=400)


async def agent(tools: dict, state: State) -> dict:
    reply = await agent_llm.bind_tools(read_tools(tools)).ainvoke(
        [SystemMessage(agent_prompt(state["plan"]))] + state["messages"])
    return {"messages": [reply]}


async def seat_taken_note(tools: dict, c: dict) -> str:
    """Stage 9: the seat_taken eval showed 7B, told only "call get_seat_layout again",
    checking B101, B102, B103 ... (even buses that do not exist) and then picking a bus
    over budget. So code reads the fresh seat map and hands the agent the answer."""
    layout = await call(tools["get_seat_layout"], {"bus_id": c["bus_id"], "date": c["date"]})
    seats = layout.get("seats", []) if isinstance(layout, dict) else []
    old_type = next((s["type"] for s in seats if s["seat"] == c["seat"]), None)
    free = [s for s in seats if s["free"]]
    same = [s["seat"] for s in free if s["type"] == old_type] or [s["seat"] for s in free]
    if not same:
        return (f"Seat {c['seat']} on {c['bus_id']} was just taken and {c['bus_id']} has no free "
                "seats left. Tell the user; do not choose another bus.")
    return (f"Seat {c['seat']} on {c['bus_id']} was just taken. Free seats on {c['bus_id']} now: "
            f"{', '.join(same)}. Keep the same bus and date. Do not call tools. "
            f"Reply in one line, then end with: CHOICE: {c['bus_id']} <seat>")


async def book(tools: dict, state: State) -> dict:
    """Plain code: no model. Runs only after ACCEPT and the user's yes."""
    c = state["choice"]
    hold = await call(tools["hold_seat"], {"bus_id": c["bus_id"], "date": c["date"], "seat": c["seat"]})
    if not hold["ok"]:                       # someone was faster: replan, do not crash
        return {"hold_id": "", "revisions": state["revisions"] + 1,
                "messages": [HumanMessage(await seat_taken_note(tools, c))]}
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


# ---------- Stage 9: more fixes the evals found ----------

def same_city(a: str | None, b: str | None) -> bool:
    city = lambda name: CITY_NAMES.get((name or "").strip().lower(), (name or "").strip().lower())
    return city(a) == city(b)


def trip_problems(choice: dict, trip: dict) -> list[str]:
    """Code checks the evals showed we need: the right day, and the right direction.
    (past_date: 7B searched "next Friday" for a past date and booked it.
     wrong_direction: 7B tried to book a Chennai -> Bangalore bus for Bangalore -> Chennai.)"""
    problems = []
    asked = trip.get("date_text")
    want = resolve_date(asked) if asked else None
    if want and want < today():
        problems.append(f"The user asked for {asked}, which is in the past. Book nothing; "
                        "ask the user for a future date.")
    elif want and resolve_date(choice["date"]) != want:
        problems.append(f"The user asked for {asked} ({want}); this choice is for another day.")
    bus = next((b for b in db.load()["buses"] if b["bus_id"] == choice["bus_id"]), None)
    if bus and trip.get("from_city") and not (same_city(bus["from"], trip["from_city"])
                                              and same_city(bus["to"], trip["to_city"])):
        problems.append(f"{bus['bus_id']} goes {bus['from']} to {bus['to']}, but the user asked for "
                        f"{trip['from_city']} to {trip['to_city']}.")
    return problems


def checked_critic(state: State) -> dict:
    """Build 3's critic, with the day and direction checks in code first."""
    choice = read_choice(state["messages"])
    problems = trip_problems(choice, state["trip"]) if choice else []
    if problems:
        return {"verdict": "REVISE", "choice": choice, "revisions": state["revisions"] + 1,
                "messages": [HumanMessage("Critic: fix these problems: " + "; ".join(problems))]}
    return critic(state)


def why_not(bus: dict, trip: dict, filters: dict) -> str | None:
    """Why one bus does not fit the user's own trip and filters, or None if it fits."""
    name = f"{bus['operator']} {bus['bus_id']}"
    if trip.get("from_city") and not (same_city(bus["from"], trip["from_city"])
                                      and same_city(bus["to"], trip["to_city"])):
        return f"{name} goes {bus['from']} to {bus['to']}."
    if filters.get("max_price") is not None and bus["price"] > filters["max_price"]:
        return f"{name} costs {bus['price']} rupees, over your budget of {filters['max_price']}."
    if filters.get("ac") and not bus["ac"]:
        return f"{name} is not an AC bus."
    if filters.get("sleeper") and not bus["sleeper"]:
        return f"{name} is not a sleeper."
    return None


def check_named(state: State) -> dict:
    """If the user named a bus or operator and NONE of those buses fit, say why and stop.
    (over_budget_named: the budget filter hid B103, so 7B never saw its price and could not
    explain. A prompt rule "do not book a different bus" was already ignored in Stage 3.)"""
    text = state["messages"][0].content.lower()
    named = [b for b in db.load()["buses"]
             if b["bus_id"].lower() in text or b["operator"].lower() in text]
    reasons = [r for b in named if (r := why_not(b, state["trip"], state["filters"]))]
    if not named or len(reasons) < len(named):        # nothing named, or a named bus fits
        return {}
    return {"messages": [AIMessage(" ".join(reasons) + " I did not book a different bus. "
                                   "Tell me if you want another bus or a higher budget.")]}


def after_check_named(state: State) -> str:
    return END if isinstance(state["messages"][-1], AIMessage) else "planner"


FORMAT_PROBLEM = "End your reply with one line"      # the critic's "no CHOICE line" complaint


def give_up(state: State) -> dict:
    """Say WHY nothing was booked. (low_budget, over_budget_named: the old reply was always
    "I couldn't find a bus that passes the checks", so the user never learned the reason.)"""
    reasons = []
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage) and m.content.startswith("Critic: fix these problems: "):
            found = [p for p in m.content.removeprefix("Critic: fix these problems: ").split("; ")
                     if not p.startswith(FORMAT_PROBLEM)]
            if found:
                reasons = found
                break
    said = next((m.content.strip() for m in reversed(state["messages"])
                 if isinstance(m, AIMessage) and not m.tool_calls and m.content.strip()
                 and "CHOICE:" not in m.content), "")
    text = "I could not book a seat."
    if said:
        text += f"\n{said}"
    if reasons:
        text += "\nWhat stopped it: " + "; ".join(reasons)
    return {"messages": [AIMessage(text + "\nPlease change the date, budget or seat type.")]}


def build(tools: dict):
    """The same graph as Build 3. partial(lookup, tools) is lookup with tools already filled in."""
    g = StateGraph(State)
    g.add_node("router", router)                 # sync nodes from Build 3 still work:
    g.add_node("planner", planner)               # LangGraph runs them in a thread
    g.add_node("check_named", check_named)       # Stage 9
    g.add_node("lookup", partial(lookup, tools))
    g.add_node("agent", partial(agent, tools))
    g.add_node("tools", ToolNode(read_tools(tools), handle_tool_errors=True))
    g.add_node("critic", checked_critic)
    g.add_node("approve", approve)
    g.add_node("declined", declined)
    g.add_node("book", partial(book, tools))
    g.add_node("notify", partial(notify, tools))
    g.add_node("give_up", give_up)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", after_router, {"planner": "check_named", END: END})
    g.add_conditional_edges("check_named", after_check_named, ["planner", END])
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