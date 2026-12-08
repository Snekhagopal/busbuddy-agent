"""Build 5: the same booking, done by a team.

    router -> manager -> (search | quality | seat) -> manager -> ... -> critic -> approve -> book -> notify

The manager has NO tools. It reads the reports and picks the next worker and task.
Each worker is a small agent <-> tools graph (the Stage 5 loop) with only the tools
it needs. A worker sees only its task, never the other workers' history.
Booking and WhatsApp stay in code (Build 4's book and notify), after the critic and your yes.
"""
import json
import operator
import re
from functools import partial
from typing import Annotated, Literal

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from build3_graph.graph import (START_STATE as GRAPH_START, State, after_approve, after_book,
                                after_critic, after_router, approve, critic, declined, give_up,
                                llm, read_choice, router)
from build4_graph_mcp.graph import book, notify, read_tools
from busbuddy.config import MODEL, NUM_CTX
from busbuddy.dates import resolve_date

MAX_DECISIONS = 6          # the manager gets at most 6 turns
WORKER_STEPS = 10          # a worker loop stops after 10 graph steps (about 5 tool rounds)


# ---------- state ----------

class TeamState(State):                 # everything from Build 3, plus:
    worker: str                         # the manager's last pick: search, quality, seat or done
    task: str                           # the manager's instruction to that worker
    decisions: int                      # how many times the manager has decided
    evidence: Annotated[list[AnyMessage], operator.add]   # every worker tool call + result, for the critic


START_STATE = {**GRAPH_START, "worker": "", "task": "", "decisions": 0, "evidence": []}


class WorkerState(MessagesState):
    filters: dict                       # search_buses reads the user's filters from here


class Next(BaseModel):
    worker: Literal["search", "quality", "seat", "done"]
    task: str = Field(description="The exact instruction for that worker, with every fact it needs. Empty when done.")


# ---------- prompts ----------

WORKER_RULES = "You report to a manager. Never ask questions; do the task, then report in a few short lines."

SEARCH_PROMPT = f"""You are the search worker of a bus-booking team in India. {WORKER_RULES}
Call search_buses once with the cities and the day from your task. Copy the day exactly as the task writes it.
Report every bus found, one line each: bus_id, operator, departs, price, date. If none, say so."""

QUALITY_PROMPT = f"""You are the quality worker of a bus-booking team. {WORKER_RULES}
Call get_reviews for every bus_id in your task.
Report one line per bus: bus_id, risk LOW or HIGH, and the reason in a few words.
HIGH means a problem a traveller would care about, such as AC not working or breakdowns."""

SEAT_PROMPT = f"""You are the seat worker of a bus-booking team. {WORKER_RULES}
Call get_seat_layout for the bus and day in your task. Pick one FREE seat of the type asked (window or aisle).
End your report with one line exactly like:
CHOICE: B101 12U"""

MANAGER_PROMPT = """You manage a bus-booking team in India. You never use tools.
You give one task at a time to one worker:
- search: finds buses for two cities and a day.
- quality: reads reviews of the bus_ids you give it and marks each LOW or HIGH risk.
- seat: picks a free seat of a given type on one bus and day.
Read the reports so far, then follow the FIRST rule that fits:
1. No search report yet: send search. Task: the two cities and the day.
2. No quality report yet: send quality. Task: every bus_id from the search report.
3. No seat report yet: send seat. Task: the cheapest bus that quality marked LOW, the day, and the seat type the user asked for (window or aisle).
If the critic or the booking step reports a problem, send the worker that can fix it.
Write days in the user's own words, e.g. "this Friday". Never work out a date yourself."""


# ---------- workers ----------

def make_worker(prompt: str, tools: list):
    """A two-node graph, agent <-> tools: exactly the Stage 5 loop, with its own prompt and tools."""
    model = llm.bind_tools(tools)

    async def agent(state: WorkerState) -> dict:
        reply = await model.ainvoke([SystemMessage(prompt)] + state["messages"])
        return {"messages": [reply]}

    g = StateGraph(WorkerState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


def make_workers(tools: dict) -> dict:
    """Each worker gets only its own tools. search_buses is Build 4's wrapper that hides the filters."""
    search_buses = read_tools(tools)[0]
    return {"search": make_worker(SEARCH_PROMPT, [search_buses]),
            "quality": make_worker(QUALITY_PROMPT, [tools["get_reviews"]]),
            "seat": make_worker(SEAT_PROMPT, [tools["get_seat_layout"]])}


def fix_seat_choice(report: str, messages: list) -> str:
    """The seat worker names a seat; code adds the bus it really looked at, and checks the seat is free.

    7B often writes "CHOICE: 12U" (no bus) or "CHOICE: 3U 12W" (two seats, one made up).
    """
    layouts = [json.loads(m.text) for m in messages
               if isinstance(m, ToolMessage) and m.name == "get_seat_layout" and m.status != "error"]
    named = re.findall(r"\b\d+[A-Z]\b", report.split("CHOICE:")[-1]) if "CHOICE:" in report else []
    if layouts:
        layout = layouts[-1]
        free = {s["seat"] for s in layout["seats"] if s["free"]}
        seat = next((n for n in named if n in free), None)
        if seat:
            return f"{report.split('CHOICE:')[0].strip()}\nCHOICE: {layout['bus_id']} {seat}".strip()
    return (report.split("CHOICE:")[0].strip() + "\nNo valid choice: no free seat was named.").strip()


async def run_worker(name: str, workers: dict, state: TeamState) -> dict:
    """Run one worker on the manager's task. Its last message is the report."""
    start = {"messages": [HumanMessage(state["task"])], "filters": state["filters"]}
    try:
        out = await workers[name].ainvoke(start, {"recursion_limit": WORKER_STEPS})
    except GraphRecursionError:
        return {"messages": [HumanMessage(f"{name} report: I could not finish this task.", name=name)]}
    report = out["messages"][-1].content.strip()
    if name == "seat":
        report = fix_seat_choice(report, out["messages"])
    # A HumanMessage: to the manager a report is input, like the user's request.
    # The manager's own turns are its decisions; name= says which worker wrote it.
    return {"messages": [HumanMessage(f"{name} report: {report}", name=name)],
            "evidence": out["messages"][1:]}          # its tool calls and results, minus the task


# ---------- manager and checks ----------

# The manager's answer is one short JSON object. num_predict caps it at 200 tokens,
# so a model that starts to ramble stops in seconds instead of minutes.
manager_llm = ChatOllama(model=MODEL, temperature=0, num_ctx=NUM_CTX, num_predict=200)


async def manager(state: TeamState) -> dict:
    """The model picks the next worker. Two stop rules are code, because 7B ignores them:
    a seat report with a valid CHOICE means done, and so does the 6th decision."""
    last = state["messages"][-1]
    if getattr(last, "name", None) == "seat" and re.search(r"CHOICE: B\d+ \d+[A-Z]", last.content):
        return {"worker": "done", "task": ""}
    if state["decisions"] >= MAX_DECISIONS:
        return {"worker": "done", "task": ""}
    decision = await manager_llm.with_structured_output(Next, method="json_schema").ainvoke(
        [SystemMessage(MANAGER_PROMPT)] + state["messages"])
    return {"worker": decision.worker, "task": decision.task, "decisions": state["decisions"] + 1}


def team_critic(state: TeamState) -> dict:
    """Build 3's critic, shown what it needs: the request, the workers' tool calls, the last seat report.
    One new rule first, in code: the bus must run on the day the user asked for."""
    seat_reports = [m for m in state["messages"] if getattr(m, "name", None) == "seat"]
    if not seat_reports:
        return revise(state, {}, "no seat chosen yet. Send the seat worker.")
    shown = [state["messages"][0]] + state["evidence"] + [seat_reports[-1]]
    choice = read_choice(shown)
    if not choice:
        return revise(state, {}, "the last seat report has no valid CHOICE. Send the seat worker again.")
    asked = state["trip"].get("date_text")
    if asked and resolve_date(choice["date"]) != resolve_date(asked):
        return revise(state, choice, f"wrong day. The user asked for {asked}. "
                                     f"Send search again with the words \"{asked}\".")
    return critic({**state, "messages": shown})


def revise(state: TeamState, choice: dict, problem: str) -> dict:
    return {"verdict": "REVISE", "choice": choice, "revisions": state["revisions"] + 1,
            "messages": [HumanMessage(f"Critic: {problem}")]}


# ---------- edges ----------

def after_manager(state: TeamState) -> str:
    return "critic" if state["worker"] == "done" else state["worker"]


def build(tools: dict):
    workers = make_workers(tools)
    g = StateGraph(TeamState)
    g.add_node("router", router)
    g.add_node("manager", manager)
    for name in workers:                                # one parent node per worker
        g.add_node(name, partial(run_worker, name, workers))
        g.add_edge(name, "manager")
    g.add_node("critic", team_critic)
    g.add_node("approve", approve)
    g.add_node("declined", declined)
    g.add_node("book", partial(book, tools))
    g.add_node("notify", partial(notify, tools))
    g.add_node("give_up", give_up)
    g.add_edge(START, "router")
    # Build 3's edge functions say "planner" and "agent": the dicts send those to the manager.
    g.add_conditional_edges("router", after_router, {"planner": "manager", END: END})
    g.add_conditional_edges("manager", after_manager, ["search", "quality", "seat", "critic"])
    g.add_conditional_edges("critic", after_critic,
                            {"approve": "approve", "agent": "manager", "give_up": "give_up"})
    g.add_conditional_edges("approve", after_approve, ["book", "declined"])
    g.add_conditional_edges("book", after_book,
                            {"notify": "notify", "agent": "manager", "give_up": "give_up"})
    g.add_edge("notify", END)
    g.add_edge("declined", END)
    g.add_edge("give_up", END)
    return g.compile(checkpointer=InMemorySaver())