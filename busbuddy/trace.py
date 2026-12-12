"""Observer: record what every run did, one JSON line per step, in traces/<trace_id>.jsonl.

A span is one timed step. Its kind is one of:
    run    the whole run (written last; it has the build name and the total tokens)
    node   one LangGraph node
    llm    one model call, with tokens in, tokens out and tokens per second
    tool   one tool call, with its args and ok / error
    guard  something code blocked: a policy rule, the critic, the token budget

Two ways spans get written:
  - Builds 1 and 2 call log_ollama, log_tool and log_guard themselves.
  - Builds 3 and 4 are LangGraph graphs: Tracer is a LangChain callback handler.
    LangGraph calls it for every node, model call and tool call, so the graph code
    does not change at all.
python -m busbuddy.report reads the files back.
"""
import json
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler

from busbuddy import config

ROOT = Path(__file__).resolve().parent.parent
_current: ContextVar[str | None] = ContextVar("trace_id", default=None)   # the run we are inside
_tokens: dict[str, int] = {}                                            # tokens so far, per run


class BudgetExceeded(RuntimeError):
    """A run used more tokens than config.MAX_TOKENS_PER_RUN."""


def traces_dir() -> Path:
    return Path(os.environ.get("BUSBUDDY_TRACES", ROOT / "traces"))     # tests use a temp folder


def current_trace() -> str | None:
    return _current.get()


def log_span(trace_id: str | None, kind: str, name: str, start: float, end: float, **extra) -> None:
    """Append one span. Outside a traced run (trace_id is None) it does nothing."""
    if trace_id is None:
        return
    folder = traces_dir()
    folder.mkdir(parents=True, exist_ok=True)
    row = {"trace_id": trace_id, "kind": kind, "name": name,
           "start": round(start, 3), "ms": round((end - start) * 1000), **extra}
    with open(folder / f"{trace_id}.jsonl", "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def new_trace_id() -> str:
    return uuid4().hex[:8]


@contextmanager
def use_trace(trace_id: str):
    """Make trace_id the current run for the code inside the with block."""
    token = _current.set(trace_id)
    try:
        yield trace_id
    finally:
        _current.reset(token)


def end_trace(trace_id: str, build: str, start: float, user_text: str = "", error: str | None = None) -> None:
    """Write the run span: total time and tokens. Call it once, when the run is over."""
    extra = {"build": build, "input": user_text[:200], **({"error": error} if error else {})}
    log_span(trace_id, "run", build, start, time.time(), tokens=_tokens.pop(trace_id, 0), **extra)


@contextmanager
def run_trace(build: str, user_text: str = ""):
    """Wrap one whole run:  with run_trace("build4", text) as trace_id: ...
    (Stage 11: the UI uses the three parts on their own, because one booking spans several clicks.)"""
    trace_id, start, error = new_trace_id(), time.time(), None
    try:
        with use_trace(trace_id):
            yield trace_id
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        end_trace(trace_id, build, start, user_text, error)


def tokens_per_second(count, duration_ns) -> float | None:
    return round(count / (duration_ns / 1e9), 1) if count and duration_ns else None


def log_llm(trace_id: str | None, name: str, start: float, tokens_in: int, tokens_out: int,
            speed: float | None) -> None:
    """Log one model call, then check the budget. Over budget: log a guard and stop the run."""
    end = time.time()
    log_span(trace_id, "llm", name, start, end, tokens_in=tokens_in, tokens_out=tokens_out,
             tokens_per_s=speed)
    if trace_id is None:
        return
    _tokens[trace_id] = _tokens.get(trace_id, 0) + tokens_in + tokens_out
    if _tokens[trace_id] > config.MAX_TOKENS_PER_RUN:
        reason = f"{_tokens[trace_id]} tokens, over the budget of {config.MAX_TOKENS_PER_RUN}"
        log_span(trace_id, "guard", "budget", end, end, reason=reason)
        raise BudgetExceeded(reason)


def log_ollama(name: str, start: float, response) -> None:
    """For the ollama library (router, Builds 1 and 2): the counts are on the raw response."""
    count = getattr(response, "eval_count", None) or 0
    log_llm(current_trace(), name, start, getattr(response, "prompt_eval_count", None) or 0, count,
            tokens_per_second(count, getattr(response, "eval_duration", None)))


def log_tool(name: str, start: float, args: dict, ok: bool, error: str | None = None) -> None:
    log_span(current_trace(), "tool", name, start, time.time(), args=args, ok=ok,
             **({"error": error[:200]} if error else {}))


def log_guard(name: str, reason: str) -> None:
    now = time.time()
    log_span(current_trace(), "guard", name, now, now, reason=reason[:300])


def blocked_reason(node: str, update) -> str | None:
    """Which graph node results mean "code stopped something"."""
    if not isinstance(update, dict):
        return None
    last = update["messages"][-1].content if update.get("messages") else ""
    if node == "critic" and update.get("verdict") == "REVISE":
        return last
    if node == "check_named" and last:                       # Stage 9: a named bus that does not fit
        return last
    if node == "book" and update.get("hold_id") == "":       # someone else took the seat
        return last
    return None


class Tracer(BaseCallbackHandler):
    """Pass it in the graph config:  {"callbacks": [Tracer(trace_id)], ...}

    LangChain calls on_*_start / on_*_end around every node, model call and tool call,
    each with a run_id. We note the start time by run_id and write the span at the end.
    """
    raise_error = True          # without this, LangChain swallows BudgetExceeded
    run_inline = True           # call us in order, not in a thread pool

    def __init__(self, trace_id: str):
        self.trace_id = trace_id
        self.started = {}       # run_id -> (name, start time, args)

    # ---- graph nodes ----
    def on_chain_start(self, serialized, inputs, *, run_id, metadata=None, **kwargs):
        name = kwargs.get("name")
        if metadata and name == metadata.get("langgraph_node"):    # the node itself, not its parts
            self.started[run_id] = (name, time.time(), None)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        if run_id not in self.started:
            return
        name, start, _ = self.started.pop(run_id)
        end = time.time()
        log_span(self.trace_id, "node", name, start, end)
        reason = blocked_reason(name, outputs)
        if reason:
            log_span(self.trace_id, "guard", name, end, end, reason=reason[:300])

    def on_chain_error(self, error, *, run_id, **kwargs):
        if run_id in self.started:                 # approve raises GraphInterrupt to pause: normal
            name, start, _ = self.started.pop(run_id)
            log_span(self.trace_id, "node", name, start, time.time(), stopped=type(error).__name__)

    # ---- model calls ----
    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        self.started[run_id] = ((metadata or {}).get("langgraph_node", "llm"), time.time(), None)

    def on_llm_end(self, response, *, run_id, **kwargs):
        name, start, _ = self.started.pop(run_id, ("llm", time.time(), None))
        message = response.generations[0][0].message
        usage = message.usage_metadata or {}
        meta = message.response_metadata or {}
        log_llm(self.trace_id, name, start, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                tokens_per_second(meta.get("eval_count"), meta.get("eval_duration")))

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.started.pop(run_id, None)

    # ---- tool calls ----
    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name", "tool")
        self.started[run_id] = (name, time.time(), inputs)

    def on_tool_end(self, output, *, run_id, **kwargs):
        if run_id not in self.started:
            return
        name, start, args = self.started.pop(run_id)
        ok = getattr(output, "status", "success") != "error"      # MCP errors come back as status="error"
        extra = {} if ok else {"error": str(getattr(output, "content", output))[:200]}
        log_span(self.trace_id, "tool", name, start, time.time(), args=args, ok=ok, **extra)

    def on_tool_error(self, error, *, run_id, **kwargs):
        if run_id in self.started:
            name, start, args = self.started.pop(run_id)
            log_span(self.trace_id, "tool", name, start, time.time(), args=args, ok=False,
                     error=str(error)[:200])