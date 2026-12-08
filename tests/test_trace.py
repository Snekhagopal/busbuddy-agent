"""Stage 10: the tracer, the budget guard and the report. A fake model, no Ollama."""
import json
from types import SimpleNamespace

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import ToolException, tool
from langgraph.graph import END, START, MessagesState, StateGraph

from busbuddy import config, report, trace
from busbuddy.trace import BudgetExceeded, Tracer, blocked_reason, run_trace


@pytest.fixture(autouse=True)
def temp_traces(tmp_path, monkeypatch):
    monkeypatch.setenv("BUSBUDDY_TRACES", str(tmp_path / "traces"))   # never into the real traces/


def spans(trace_id: str) -> list[dict]:
    return [json.loads(line) for line in (trace.traces_dir() / f"{trace_id}.jsonl").read_text().splitlines()]


class FakeModel(BaseChatModel):
    """Answers "ok" and reports 100 tokens in, 20 out, like ChatOllama does."""
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = AIMessage("ok", usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                          response_metadata={"eval_count": 20, "eval_duration": 2_000_000_000})
        return ChatResult(generations=[ChatGeneration(message=reply)])

    @property
    def _llm_type(self) -> str:
        return "fake"


@tool
async def double(x: int) -> int:
    """Double a number."""
    return x * 2


@tool
async def broken(bus_id: str) -> str:
    """Always fails, like a server error."""
    raise ToolException(f"Unknown bus_id '{bus_id}'")


def tiny_graph():
    """router (sync) -> critic (says REVISE) -> agent (async: two tools, one model call)."""
    def router(state):
        return {}

    def critic(state):
        return {"verdict": "REVISE", "messages": [HumanMessage("Critic: fix these problems: over budget")]}

    async def agent(state):
        await double.ainvoke({"x": 2})                        # no config passed, like lookup()
        try:
            await broken.ainvoke({"bus_id": "B999"})
        except ToolException:
            pass
        return {"messages": [await FakeModel().ainvoke("hi")]}

    class S(MessagesState):
        verdict: str

    g = StateGraph(S)
    for name, node in [("router", router), ("critic", critic), ("agent", agent)]:
        g.add_node(name, node)
    g.add_edge(START, "router")
    g.add_edge("router", "critic")
    g.add_edge("critic", "agent")
    g.add_edge("agent", END)
    return g.compile()


def test_log_span_writes_one_json_line_and_nothing_outside_a_run():
    trace.log_span(None, "node", "x", 0, 1)                   # no trace: no file
    assert not trace.traces_dir().exists()
    trace.log_span("abc", "node", "router", 10.0, 10.25, extra="y")
    assert spans("abc") == [{"trace_id": "abc", "kind": "node", "name": "router",
                             "start": 10.0, "ms": 250, "extra": "y"}]


def test_run_trace_writes_the_run_span_last_and_resets():
    with run_trace("build1", "hello") as trace_id:
        assert trace.current_trace() == trace_id
        trace.log_guard("input", "blocked")
    assert trace.current_trace() is None
    kinds = [s["kind"] for s in spans(trace_id)]
    assert kinds == ["guard", "run"]
    assert spans(trace_id)[-1]["build"] == "build1" and spans(trace_id)[-1]["tokens"] == 0


def test_log_ollama_reads_the_raw_response():
    fake = SimpleNamespace(prompt_eval_count=812, eval_count=64, eval_duration=4_000_000_000)
    with run_trace("build1") as trace_id:
        trace.log_ollama("router", 0.0, fake)
    llm, run = spans(trace_id)
    assert (llm["tokens_in"], llm["tokens_out"], llm["tokens_per_s"]) == (812, 64, 16.0)
    assert run["tokens"] == 876


def test_budget_guard_stops_the_run(monkeypatch):
    monkeypatch.setattr(config, "MAX_TOKENS_PER_RUN", 100)
    with pytest.raises(BudgetExceeded, match="over the budget of 100"):
        with run_trace("build1") as trace_id:
            trace.log_llm(trace_id, "agent", 0.0, 80, 10, None)     # 90: fine
            trace.log_llm(trace_id, "agent", 0.0, 30, 5, None)      # 125: stop
    guard = [s for s in spans(trace_id) if s["kind"] == "guard"]
    assert guard[0]["name"] == "budget"
    assert "BudgetExceeded" in spans(trace_id)[-1]["error"]


async def test_tracer_sees_nodes_model_calls_tools_and_guards():
    with run_trace("build4") as trace_id:
        await tiny_graph().ainvoke({"messages": [("user", "hi")]}, {"callbacks": [Tracer(trace_id)]})
    found = {(s["kind"], s["name"]) for s in spans(trace_id)}
    assert {("node", "router"), ("node", "critic"), ("node", "agent"),
            ("llm", "agent"), ("tool", "double"), ("tool", "broken"),
            ("guard", "critic"), ("run", "build4")} <= found
    tools = {s["name"]: s for s in spans(trace_id) if s["kind"] == "tool"}
    assert tools["double"]["ok"] is True and tools["double"]["args"] == {"x": 2}
    assert tools["broken"]["ok"] is False and "B999" in tools["broken"]["error"]
    assert spans(trace_id)[-1]["tokens"] == 120


async def test_tracer_budget_stops_a_graph(monkeypatch):
    monkeypatch.setattr(config, "MAX_TOKENS_PER_RUN", 50)
    with pytest.raises(BudgetExceeded):
        with run_trace("build4") as trace_id:
            await tiny_graph().ainvoke({"messages": [("user", "hi")]}, {"callbacks": [Tracer(trace_id)]})


def test_blocked_reason_knows_which_results_are_blocks():
    revise = {"verdict": "REVISE", "messages": [HumanMessage("Critic: fix these problems: x")]}
    assert blocked_reason("critic", revise) == "Critic: fix these problems: x"
    assert blocked_reason("critic", {"verdict": "ACCEPT"}) is None
    assert blocked_reason("check_named", {"messages": [AIMessage("B103 costs 1250")]}) == "B103 costs 1250"
    assert blocked_reason("check_named", {}) is None
    assert blocked_reason("book", {"hold_id": "", "messages": [HumanMessage("12U was just taken")]})
    assert blocked_reason("book", {"hold_id": "H-7781", "messages": [AIMessage("Held")]}) is None


def test_report_totals_and_table(capsys):
    with run_trace("build1", "Book me a bus") as trace_id:
        trace.log_ollama("router", 0.0, SimpleNamespace(prompt_eval_count=300, eval_count=20, eval_duration=10**9))
        trace.log_tool("search_buses", 0.0, {"from_city": "Chennai"}, ok=True)
        trace.log_tool("hold_seat", 0.0, {"bus_id": "B103"}, ok=False, error="blocked")
        trace.log_guard("policy", "B103 is over budget")
    t = report.totals(spans(trace_id))
    assert (t["llm_calls"], t["tool_calls"], t["tool_errors"], t["guards"], t["tokens"]) == (1, 2, 1, 1, 320)

    report.print_one(trace_id)
    out = capsys.readouterr().out
    assert "1 LLM calls, 2 tool calls (1 errors), 1 guard blocks, 320 tokens" in out
    assert "B103 is over budget" in out

    report.print_all()
    assert "| build1 | 1 | 1.0 | 2.0 | 1.0 | 320 |" in capsys.readouterr().out