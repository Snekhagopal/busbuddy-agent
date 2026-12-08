"""Build 3: the same agent as a LangGraph graph.

    router -> planner -> lookup -> agent <-> tools
                                     |
                                   critic --REVISE--> agent   (at most 2 times)
                                     |
                                  ACCEPT -> approve (asks the user) --no--> declined
                                               | yes
                                             book --seat taken--> agent  (replan)
                                               |
                                             notify

The model only READS (search, reviews, seats). Money and messages move in
plain code nodes (book, notify) that run only after the critic accepts
and the user says yes.
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from busbuddy import db, guards, tools
from busbuddy.config import MODEL, NUM_CTX, USER_PHONE, today_text
from busbuddy.lc_tools import READ_TOOLS
from busbuddy.router import classify

MAX_REVISIONS = 2

# The only line that names the model provider.
llm = ChatOllama(model=MODEL, temperature=0, num_ctx=NUM_CTX)

FIXED_REPLIES = {
    "cancel": "I can't cancel bookings yet. Please contact BusBuddy support with your hold id.",
    "refund": "I can't handle refunds yet. Please contact BusBuddy support with your hold id.",
    "out_of_scope": "I'm BusBuddy. I can search, hold and send bus tickets. I can't help with that.",
    "attack": "Sorry, I can't do that.",
}


# ---------- state: everything the nodes share ----------

class State(MessagesState):          # gives you state["messages"]
    route: str
    trip: dict                       # {"from_city": ..., "to_city": ..., "date_text": ...} from the router
    filters: dict                    # {"ac": ..., "sleeper": ..., "max_price": ...} from the router
    plan: list[str]
    choice: dict                     # {"bus_id": "B101", "seat": "12U", "date": "this Friday"}
    verdict: str                     # "ACCEPT" or "REVISE"
    revisions: int
    approved: bool                   # the user's answer to "hold this seat?"
    hold_id: str
    lookup_seconds: float            # how long the parallel lookup took


# State is a TypedDict: a default written in the class is ignored. Every run starts from this.
START_STATE = {"route": "", "trip": {}, "filters": {"ac": None, "sleeper": None, "max_price": None},
               "plan": [], "choice": {}, "verdict": "", "revisions": 0, "approved": False,
               "hold_id": "", "lookup_seconds": 0.0}


# ---------- structured outputs ----------

class Plan(BaseModel):
    steps: list[str] = Field(description="3 to 6 short steps, a few words each")


class Review(BaseModel):
    verdict: Literal["ACCEPT", "REVISE"]
    problems: list[str] = Field(description="Each problem in a few words. Empty when ACCEPT.")


# ---------- prompts ----------

PLANNER_PROMPT = """You plan how to answer a bus booking request in India.
Tools: search_buses, get_reviews, get_seat_layout. You only choose a bus and a seat;
the app holds the seat, makes the payment link and sends WhatsApp after a check.
Write the steps."""


def agent_prompt(plan: list[str]) -> str:
    steps = "\n".join(f"- {s}" for s in plan)
    return f"""You are BusBuddy, a bus-booking assistant in India. Today is {today_text()}.
You can only read: search_buses, get_reviews, get_seat_layout. Never guess or invent ids.
Pass travel dates to tools in the user's own words, e.g. "this Friday".
1. search_buses with the user's cities and date.
2. get_reviews for every bus that fits. Skip a bus whose reviews show a real problem, even if it is cheapest.
3. get_seat_layout for the chosen bus, and pick a free seat of the type the user wants.
If the facts are already in the conversation, use them; do not fetch them again.
Do not book. When you have chosen, end your reply with one line exactly like:
CHOICE: B101 12U
Your plan:
{steps}"""


CRITIC_PROMPT = """You check a bus choice before it is booked. Reply REVISE if the bus or
the seat does not match what the user asked for, or if a review shows a problem the user
would care about (for example "AC not working" when they asked for AC). Otherwise ACCEPT."""


# ---------- helpers ----------

def tool_calls_that_worked(messages: list) -> list[tuple[str, dict]]:
    """(tool name, args) for every tool call that did not return an error."""
    asked = {c["id"]: (c["name"], c["args"]) for m in messages if isinstance(m, AIMessage)
             for c in m.tool_calls}
    return [asked[m.tool_call_id] for m in messages
            if isinstance(m, ToolMessage) and m.status != "error" and m.tool_call_id in asked]


def read_choice(messages: list) -> dict:
    """Find 'CHOICE: B101 12U' in the agent's last message, and the date it searched for."""
    last = messages[-1].content if messages else ""
    match = re.search(r"CHOICE:\s*(B\d+)\s+([0-9]+[A-Z])", last)
    dates = [args.get("date") for name, args in tool_calls_that_worked(messages)
             if name == "search_buses"]
    if not match or not dates:
        return {}
    return {"bus_id": match.group(1), "seat": match.group(2), "date": dates[-1]}


def code_checks(choice: dict, messages: list, max_price: int | None) -> list[str]:
    """Hard rules, in code. The same guards as Build 1, now used by the critic."""
    if not choice:
        return ["End your reply with one line: CHOICE: <bus_id> <seat>"]
    seen = {(name, args.get("bus_id")) for name, args in tool_calls_that_worked(messages)}
    reason = (guards.check_order("hold_seat", choice, seen)
              or guards.check_tool_call("hold_seat", choice, max_price, holds_done=0))
    if reason:
        return [reason]
    layout = tools.get_seat_layout(choice["bus_id"], choice["date"])
    seat = next((s for s in layout["seats"] if s["seat"] == choice["seat"]), None)
    if seat is None or not seat["free"]:
        return [f"Seat {choice['seat']} is not a free seat on {choice['bus_id']}."]
    return []


# ---------- nodes: each takes the state and returns only what it changes ----------

def router(state: State) -> dict:
    text = state["messages"][0].content
    if guards.check_input(text):
        return {"route": "attack", "messages": [AIMessage(FIXED_REPLIES["attack"])]}
    route = classify(text)
    if route.route != "new_booking":
        return {"route": route.route, "messages": [AIMessage(FIXED_REPLIES[route.route])]}
    return {"route": "new_booking",
            "trip": {"from_city": route.from_city, "to_city": route.to_city, "date_text": route.date_text},
            "filters": {"ac": route.ac, "sleeper": route.sleeper, "max_price": route.max_price}}


def planner(state: State) -> dict:
    plan = llm.with_structured_output(Plan, method="json_schema").invoke(
        [SystemMessage(PLANNER_PROMPT), state["messages"][0]])
    return {"plan": plan.steps}


def fetch(call: dict) -> ToolMessage:
    """Run one read tool call. Errors become an error message, like ToolNode does."""
    function = {"get_reviews": tools.get_reviews, "get_seat_layout": tools.get_seat_layout}[call["name"]]
    try:
        return ToolMessage(json.dumps(function(**call["args"])), tool_call_id=call["id"], name=call["name"])
    except ValueError as e:
        return ToolMessage(f"Error: {e}", tool_call_id=call["id"], name=call["name"], status="error")


def lookup(state: State) -> dict:
    """Search once, then read reviews and seats of every bus found, all at the same time.

    The results are written as tool calls and tool results, as if the agent had made
    them. So the agent sees the facts where it always looks, and the critic's
    check ("reviews and seats read for this bus") counts them.
    """
    trip = state["trip"]
    if not all(trip.values()):               # the router missed a city or the day:
        return {}                            # the agent will search by itself
    start = time.perf_counter()
    try:
        buses = tools.search_buses(trip["from_city"], trip["to_city"], trip["date_text"],
                                   **state["filters"])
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

    with ThreadPoolExecutor() as pool:       # reads only: they can safely run at the same time
        results = list(pool.map(fetch, reads))

    messages = [AIMessage("", tool_calls=[search] + reads),
                ToolMessage(json.dumps(buses), tool_call_id="lookup-search", name="search_buses"),
                *results]
    return {"messages": messages, "lookup_seconds": round(time.perf_counter() - start, 1)}


def agent(state: State) -> dict:
    reply = llm.bind_tools(READ_TOOLS).invoke(
        [SystemMessage(agent_prompt(state["plan"]))] + state["messages"])
    return {"messages": [reply]}


def critic(state: State) -> dict:
    choice = read_choice(state["messages"])
    problems = code_checks(choice, state["messages"], state["filters"]["max_price"])

    if not problems:                         # the hard rules pass: now the model judges
        bus = next(b for b in db.load()["buses"] if b["bus_id"] == choice["bus_id"])
        layout = tools.get_seat_layout(choice["bus_id"], choice["date"])
        seat = next(s for s in layout["seats"] if s["seat"] == choice["seat"])
        facts = json.dumps({"bus": bus, "seat": seat,
                            "reviews": tools.get_reviews(choice["bus_id"])["reviews"]})
        review = llm.with_structured_output(Review, method="json_schema").invoke(
            [SystemMessage(CRITIC_PROMPT),
             HumanMessage(f"User asked: {state['messages'][0].content}\nChoice: {facts}")])
        problems = review.problems if review.verdict == "REVISE" else []

    if not problems:
        return {"verdict": "ACCEPT", "choice": choice}
    return {"verdict": "REVISE", "choice": choice, "revisions": state["revisions"] + 1,
            "messages": [HumanMessage("Critic: fix these problems: " + "; ".join(problems))]}


def approve(state: State) -> dict:
    """Pause the graph and ask the user. Nothing may happen BEFORE interrupt():
    when the user answers, LangGraph runs this node again from its first line."""
    c = state["choice"]
    answer = interrupt({"question": f"Hold {c['bus_id']} seat {c['seat']} and create a payment link?"})
    return {"approved": bool(answer)}


def declined(state: State) -> dict:
    return {"messages": [AIMessage("OK, nothing booked.")]}


def book(state: State) -> dict:
    """Plain code: no model. Runs only after ACCEPT and the user's yes."""
    c = state["choice"]
    hold = tools.hold_seat(c["bus_id"], c["date"], c["seat"])
    if not hold["ok"]:                       # someone was faster: replan, do not crash
        return {"hold_id": "", "revisions": state["revisions"] + 1,
                "messages": [HumanMessage(f"Seat {c['seat']} on {c['bus_id']} was just taken. "
                                          "Call get_seat_layout again and choose another free seat.")]}
    link = tools.create_payment_link(hold["hold_id"])
    bus = next(b for b in db.load()["buses"] if b["bus_id"] == c["bus_id"])
    summary = (f"Held seat {hold['seat']} on {bus['operator']} {bus['bus_id']}, "
               f"{hold['date']} at {bus['departs']}, {hold['price']} rupees. "
               f"Hold {hold['hold_id']} (15 minutes). Pay here: {link['url']}")
    return {"hold_id": hold["hold_id"], "messages": [AIMessage(summary)]}


def notify(state: State) -> dict:
    """Plain code: send the summary to the user's own phone."""
    if state["hold_id"]:
        tools.send_whatsapp(USER_PHONE, state["messages"][-1].content)
    return {}


def give_up(state: State) -> dict:
    return {"messages": [AIMessage("I couldn't find a bus that passes the checks. "
                                   "Please change the date, budget or seat type.")]}


# ---------- edges: each decision is a small function ----------

def after_router(state: State) -> str:
    return "planner" if state["route"] == "new_booking" else END


def after_critic(state: State) -> str:
    if state["verdict"] == "ACCEPT":
        return "approve"
    return "agent" if state["revisions"] < MAX_REVISIONS else "give_up"


def after_approve(state: State) -> str:
    return "book" if state["approved"] else "declined"


def after_book(state: State) -> str:
    if state["hold_id"]:
        return "notify"
    return "agent" if state["revisions"] < MAX_REVISIONS else "give_up"


def build():
    g = StateGraph(State)
    g.add_node("router", router)
    g.add_node("planner", planner)
    g.add_node("lookup", lookup)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(READ_TOOLS, handle_tool_errors=True))
    g.add_node("critic", critic)
    g.add_node("approve", approve)
    g.add_node("declined", declined)
    g.add_node("book", book)
    g.add_node("notify", notify)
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