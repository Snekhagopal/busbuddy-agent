"""Build 4: the MCP tools inside LangGraph. Real server processes, no model calls."""
import json
import time

import pytest

from build3_graph.graph import START_STATE
from build4_graph_mcp.graph import book, build, lookup, notify, read_tools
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
    assert "just taken" in update["messages"][-1].content


async def test_graph_builds_with_the_mcp_tools():
    async with open_tools() as tools:
        app = build(tools)
    assert {"router", "lookup", "agent", "tools", "critic", "approve", "book", "notify"} <= set(app.nodes)