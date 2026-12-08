"""Build 5: the team. Fixed inputs for the code parts; one llm test for a real worker."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from build4_graph_mcp.mcp_tools import open_tools
from build5_team.graph import (MAX_DECISIONS, START_STATE, after_manager, build, fix_seat_choice,
                               make_workers, manager, run_worker, team_critic)
from busbuddy import tools

USER = HumanMessage("Book me a bus from Chennai to Bangalore this Friday night. "
                    "AC sleeper, under 1200 rupees, window seat.")


def call_and_result(call_id: str, name: str, args: dict, content: str = "{}") -> list:
    """One tool call and its result, the way a worker's messages hold them."""
    return [AIMessage("", tool_calls=[{"id": call_id, "name": name, "args": args}]),
            ToolMessage(content, tool_call_id=call_id, name=name)]


def team_state(**changes) -> dict:
    return {**START_STATE, "messages": [USER],
            "filters": {"ac": True, "sleeper": True, "max_price": 1200}, **changes}


class FakeWorker:
    """Stands in for a worker graph: returns fixed messages, or raises."""
    def __init__(self, messages=None, error=None):
        self.messages, self.error = messages, error
        self.got = None

    async def ainvoke(self, start, config):
        self.got = start
        if self.error:
            raise self.error
        return {"messages": start["messages"] + self.messages}


async def test_each_worker_has_only_its_own_tools():
    async with open_tools() as tools:
        workers = make_workers(tools)
        app = build(tools)
    own = {name: set(w.nodes["tools"].bound.tools_by_name) for name, w in workers.items()}
    assert own == {"search": {"search_buses"}, "quality": {"get_reviews"}, "seat": {"get_seat_layout"}}
    assert {"manager", "search", "quality", "seat", "critic", "approve", "book"} <= set(app.nodes)


async def test_worker_sees_only_its_task_and_reports_by_name():
    fake = FakeWorker(call_and_result("r1", "get_reviews", {"bus_id": "B102"})
                      + [AIMessage("B102 HIGH: AC not working")])
    update = await run_worker("quality", {"quality": fake},
                              team_state(task="Check reviews of B102", messages=[USER, AIMessage("x")]))
    assert [m.content for m in fake.got["messages"]] == ["Check reviews of B102"]   # not the history
    assert fake.got["filters"]["max_price"] == 1200
    report = update["messages"][0]
    assert report.name == "quality" and report.content == "quality report: B102 HIGH: AC not working"
    assert len(update["evidence"]) == 3            # tool call, result, final answer; the task is left out


async def test_a_stuck_worker_reports_failure():
    update = await run_worker("seat", {"seat": FakeWorker(error=GraphRecursionError("loop"))},
                              team_state(task="Pick a seat"))
    assert "could not finish" in update["messages"][0].content
    assert "evidence" not in update


async def test_manager_stops_after_max_decisions():
    update = await manager(team_state(decisions=MAX_DECISIONS))    # no model call
    assert update["worker"] == "done"


async def test_manager_stops_on_a_valid_seat_choice():
    seat = HumanMessage("seat report: CHOICE: B101 12U", name="seat")
    update = await manager(team_state(messages=[USER, seat], decisions=3))     # no model call
    assert update["worker"] == "done"


def test_after_manager():
    assert after_manager({"worker": "quality"}) == "quality"
    assert after_manager({"worker": "done"}) == "critic"


def test_critic_wants_a_seat_report():
    update = team_critic(team_state())
    assert update["verdict"] == "REVISE" and "seat worker" in update["messages"][-1].content


def test_critic_blocks_a_seat_whose_reviews_nobody_read():
    evidence = (call_and_result("s1", "search_buses", {"from_city": "Chennai", "to_city": "Bangalore",
                                                       "date": "this Friday"})
                + call_and_result("l1", "get_seat_layout", {"bus_id": "B101", "date": "2026-12-11"}))
    seat = AIMessage("seat report: 12U is a free window seat.\nCHOICE: B101 12U", name="seat")
    update = team_critic(team_state(evidence=evidence, messages=[USER, seat]))
    assert update["verdict"] == "REVISE"
    assert update["choice"] == {"bus_id": "B101", "seat": "12U", "date": "this Friday"}
    assert "get_reviews" in update["messages"][-1].content


@pytest.mark.llm
async def test_quality_worker_flags_b102():
    async with open_tools() as tools:
        update = await run_worker("quality", make_workers(tools),
                                  team_state(task="Check the reviews of B101 and B102."))
    report = update["messages"][0].content
    line = next(l for l in report.splitlines() if "B102" in l)
    assert "HIGH" in line, report
    assert {c["args"]["bus_id"] for m in update["evidence"] for c in getattr(m, "tool_calls", [])} == {"B101", "B102"}


def test_critic_blocks_the_wrong_day():
    evidence = (call_and_result("s1", "search_buses", {"from_city": "Chennai", "to_city": "Bangalore",
                                                       "date": "2026-12-15"})
                + call_and_result("r1", "get_reviews", {"bus_id": "B101"})
                + call_and_result("l1", "get_seat_layout", {"bus_id": "B101", "date": "2026-12-15"}))
    seat = AIMessage("seat report: CHOICE: B101 12U", name="seat")
    update = team_critic(team_state(evidence=evidence, messages=[USER, seat],
                                    trip={"from_city": "Chennai", "to_city": "Bangalore",
                                          "date_text": "this Friday"}))      # Friday is 2026-12-11
    assert update["verdict"] == "REVISE" and "wrong day" in update["messages"][-1].content


def layout_message(bus_id: str) -> ToolMessage:
    layout = tools.get_seat_layout(bus_id, "2026-12-11")
    return ToolMessage(json.dumps(layout, indent=2), tool_call_id="l1", name="get_seat_layout")


def test_fix_seat_choice_adds_the_bus_the_worker_read():
    assert fix_seat_choice("CHOICE: 12U", [layout_message("B101")]) == "CHOICE: B101 12U"


def test_fix_seat_choice_skips_a_made_up_seat():
    fixed = fix_seat_choice("Window seat found.\nCHOICE: 99Z 12U", [layout_message("B101")])
    assert fixed == "Window seat found.\nCHOICE: B101 12U"


def test_fix_seat_choice_says_so_when_no_free_seat_was_named():
    fixed = fix_seat_choice("CHOICE: 12W", [layout_message("B101")])
    assert "CHOICE:" not in fixed and "No valid choice" in fixed