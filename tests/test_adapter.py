"""Build 4: the MCP tools inside LangGraph. Real server processes, no model calls."""
import json
import time

import pytest

from build3_graph.graph import START_STATE
from langchain_core.messages import AIMessage, HumanMessage

from build4_graph_mcp.graph import (book, build, check_named, give_up, lookup, notify, read_tools,
                                   trip_problems)
from build4_graph_mcp.mcp_tools import call, open_tools
from busbuddy import db

FRI = "2026-12-11"
TRIP = {"from_city": "Chennai", "to_city": "Bangalore", "date_text": "this Friday"}
FILTERS = {"ac": True, "sleeper": True, "max_price": 1200}


async def test_six_tools_load():
    async with open_tools() as tools:
        assert set(tools) == {"search_buses", "get_reviews", "get_seat_layout",
                              "hold_seat", "create_payment_link", "send_whatsapp"}


async def test_servers_share_one_database():
    async with open_tools() as tools:
        first = await call(tools["hold_seat"], {"bus_id": "B101", "date": FRI, "seat": "12U"})
        assert first["hold_id"] == "H-7781"
        assert "H-7781" in json.dumps(db.load()["holds"])       # the server wrote db.json
        again = await call(tools["hold_seat"], {"bus_id": "B101", "date": FRI, "seat": "12U"})
        assert again["ok"] is False and again["error"] == "seat_taken"


async def test_call_turns_a_server_error_into_valueerror():
    async with open_tools() as tools:
        with pytest.raises(ValueError, match="B999"):
            await call(tools["get_reviews"], {"bus_id": "B999"})
        assert await call(tools["search_buses"], {"from_city": "Chennai", "to_city": "Delhi",
                                                  "date": "this Friday"}) == []


async def test_model_never_sees_the_filters():
    async with open_tools() as tools:
        assert "max_price" in tools["search_buses"].args          # the raw MCP tool shows it
        search = read_tools(tools)[0]
        assert set(search.tool_call_schema.model_json_schema()["properties"]) == {"from_city", "to_city", "date"}


async def test_lookup_reads_in_parallel(monkeypatch):
    monkeypatch.setenv("SLOW_TOOLS", "1")         # set BEFORE the servers start: they copy the env
    async with open_tools() as tools:
        start = time.perf_counter()
        update = await lookup(tools, {**START_STATE, "trip": TRIP, "filters": FILTERS})
        seconds = time.perf_counter() - start
    reads = update["messages"][2:]
    assert len(reads) == 4                        # reviews + seats for B101 and B102
    assert all(m.status == "success" for m in reads)
    assert seconds < 3.5, f"4 reads of 1 s each took {seconds:.1f}s: one after another takes 4+"


async def test_lookup_skips_an_unclear_trip():
    async with open_tools() as tools:
        trip = {**TRIP, "date_text": None}
        assert await lookup(tools, {**START_STATE, "trip": trip, "filters": FILTERS}) == {}


async def test_book_then_notify_through_the_servers():
    choice = {"bus_id": "B101", "seat": "12U", "date": "this Friday"}
    async with open_tools() as tools:
        update = await book(tools, {**START_STATE, "choice": choice, "messages": []})
        assert update["hold_id"] == "H-7781"
        assert "Pay here" in update["messages"][-1].content
        await notify(tools, {**START_STATE, "hold_id": "H-7781", "messages": update["messages"]})
    data = db.load()
    assert "H-7781" in json.dumps(data["holds"])
    assert "H-7781" in json.dumps(data["messages"])


async def test_book_replans_when_the_seat_is_taken():
    choice = {"bus_id": "B101", "seat": "12U", "date": "this Friday"}
    async with open_tools() as tools:
        await call(tools["hold_seat"], {"bus_id": "B101", "date": FRI, "seat": "12U"})   # someone else
        update = await book(tools, {**START_STATE, "choice": choice, "messages": [], "revisions": 0})
    assert update["hold_id"] == "" and update["revisions"] == 1
    note = update["messages"][-1].content
    assert "just taken" in note
    assert "8U, 12L" in note and "5L" not in note    # Stage 9: code lists the free window seats
    assert "CHOICE: B101" in note                    # and keeps the agent on the same bus


async def test_graph_builds_with_the_mcp_tools():
    async with open_tools() as tools:
        app = build(tools)
    assert {"router", "lookup", "agent", "tools", "critic", "approve", "book", "notify"} <= set(app.nodes)


# ---------- Stage 9: the fixes the evals found ----------

B101_FRIDAY = {"bus_id": "B101", "seat": "12U", "date": "this Friday"}


def test_trip_problems_pass_a_good_choice():
    assert trip_problems(B101_FRIDAY, TRIP) == []


def test_trip_problems_refuse_a_past_date():
    problems = trip_problems({**B101_FRIDAY, "date": "next Friday"}, {**TRIP, "date_text": "2026-12-01"})
    assert len(problems) == 1 and "in the past" in problems[0]


def test_trip_problems_catch_another_day():
    problems = trip_problems({**B101_FRIDAY, "date": "2026-12-15"}, TRIP)
    assert problems == ["The user asked for this Friday (2026-12-11); this choice is for another day."]


def test_trip_problems_catch_the_wrong_direction():
    trip = {"from_city": "Bangalore", "to_city": "Chennai", "date_text": "this Friday"}
    problems = trip_problems(B101_FRIDAY, trip)
    assert problems == ["B101 goes Chennai to Bangalore, but the user asked for Bangalore to Chennai."]


def test_give_up_says_why():
    messages = [HumanMessage("Chennai to Bangalore under 1000"),
                AIMessage("B102 is the only bus under 1000, but its AC is not working."),
                HumanMessage("Critic: fix these problems: End your reply with one line: CHOICE: <bus_id> <seat>"),
                HumanMessage("Critic: fix these problems: Reviews say the AC is not working")]
    reply = give_up({**START_STATE, "messages": messages})["messages"][0].content
    assert "B102 is the only bus under 1000" in reply             # the agent's own explanation
    assert "What stopped it: Reviews say the AC is not working" in reply
    assert "End your reply" not in reply                          # not the format complaint


def named_state(text: str) -> dict:
    return {**START_STATE, "messages": [HumanMessage(text)], "trip": TRIP, "filters": FILTERS}


def test_check_named_explains_a_named_bus_over_budget():
    update = check_named(named_state("Book Orange Lines bus B103, budget 1200"))
    assert "Orange Lines B103 costs 1250 rupees, over your budget of 1200." in update["messages"][0].content


def test_check_named_lets_a_fitting_bus_through():
    assert check_named(named_state("Book Kaveri Travels, AC sleeper")) == {}     # B101 fits, B105 does not
    assert check_named(named_state("Any AC sleeper bus")) == {}                   # nothing named