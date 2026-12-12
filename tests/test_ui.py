"""Stage 11: the chat UI. The page and its helpers, with the real MCP servers, no model."""
import pytest

gr = pytest.importorskip("gradio")          # skip, not fail, until gradio is installed

from langchain_core.messages import AIMessage, HumanMessage

from build4_graph_mcp.mcp_tools import call
from busbuddy.trace import Tracer
from ui.app import Agent, describe, make_ui, new_booking, trace_text


def test_page_builds_without_starting_anything():
    assert isinstance(make_ui(None), gr.Blocks)


def test_each_booking_gets_its_own_thread_and_trace():
    a, b = new_booking("Book me a bus"), new_booking("Book me a bus")
    assert a["config"]["configurable"]["thread_id"] == a["trace_id"] != b["trace_id"]
    assert isinstance(a["config"]["callbacks"][0], Tracer)
    assert a["waiting"] is False


def test_describe_says_what_each_node_did():
    calls = AIMessage("", tool_calls=[{"name": "get_reviews", "args": {"bus_id": "B101"}, "id": "1"}])
    assert describe("router", {"route": "new_booking", "filters": {"max_price": 1200}}) == \
        "new_booking, filters {'max_price': 1200}"
    assert describe("agent", {"messages": [calls]}) == 'calls get_reviews {"bus_id": "B101"}'
    assert describe("critic", {"verdict": "REVISE", "choice": None,
                               "messages": [HumanMessage("over budget")]}) == "REVISE None: over budget"
    assert describe("book", {"hold_id": "H-7781"}) == "held H-7781"
    assert describe("approve", {"approved": False}) == "you said no"
    assert describe("give_up", {"messages": [AIMessage("I could not book a seat.")]}) == "I could not book a seat."


def test_trace_text_before_the_first_step(tmp_path, monkeypatch):
    monkeypatch.setenv("BUSBUDDY_TRACES", str(tmp_path))
    assert "shows here" in trace_text(None)
    assert "waiting for the first step" in trace_text(new_booking("hi"))


def test_agent_keeps_the_servers_in_its_own_thread():
    agent = Agent()
    try:
        assert len(agent.tools) == 7                # 6 demo tools and search_web_buses
        reviews = agent.run(call(agent.tools["get_reviews"], {"bus_id": "B102"}))   # a job on its loop
        assert "AC not working" in str(reviews)
    finally:
        agent.close()
    assert agent._served.done()                 # the servers closed in the task that opened them