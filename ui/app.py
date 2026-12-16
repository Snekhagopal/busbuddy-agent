"""Stage 11: a chat UI in your browser. Free and local model.

    python -m ui.app          # opens http://127.0.0.1:7860

Two sources: "Live web" runs Build 6 (real buses, with links to book them), and
"Demo data" runs Build 4 (the 5 sample buses, with the full hold and pay flow).
The builds do not change. The UI only:
  - sends your message into the graph and shows each node as it finishes
  - turns the graph's pause at `approve` into two buttons
  - shows this booking's trace (Stage 10) next to the chat
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")    # Gradio sends no usage data

import asyncio
import concurrent.futures
import json
import queue
import threading
import time

import gradio as gr
from langgraph.types import Command

from build3_graph.graph import START_STATE
from build4_graph_mcp.graph import build
from build4_graph_mcp.mcp_tools import SERVERS, call, open_tools
from build6_web.graph import WEB_SERVERS, WEB_START_STATE
from build6_web.graph import build as build_web
from busbuddy import db, report
from busbuddy.trace import Tracer, end_trace, new_trace_id, use_trace

LIVE, DEMO = "Live web", "Demo data"
EXAMPLES = [
    "Chennai to Madurai tomorrow night, AC sleeper, under 1000 rupees.",
    "Book me a bus from Chennai to Bangalore this Friday night. AC sleeper, under 1200 rupees, window seat.",
    "Friday night Chennai to Bangalore bus venum, AC sleeper, 1200 kulla, window seat.",
    "Chennai to Bangalore this Friday night, AC sleeper, under 1000 rupees.",
    "Book Orange Lines bus B103 from Chennai to Bangalore this Friday night. AC sleeper, my budget is 1200 rupees.",
    "Book me a flight to Delhi tomorrow.",
]


class Agent:
    """Build 4 in its own thread, with its own event loop.

    The MCP servers belong to the event loop (and the task) that started them, but
    Gradio calls our functions from its own worker threads. So the agent gets one
    long-lived loop: the servers start once, and every click sends a job to that loop.
    """

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self._ready = concurrent.futures.Future()
        self._served = asyncio.run_coroutine_threadsafe(self._serve(), self.loop)
        self._ready.result(timeout=120)                 # wait for the servers (or their error)

    async def _serve(self):
        """Open the servers, then wait until close(). Opening and closing must happen in
        the same task: the MCP client refuses to be closed from another one."""
        try:
            async with open_tools({**SERVERS, **WEB_SERVERS}) as tools:
                self.tools, self.apps = tools, {DEMO: build(tools), LIVE: build_web(tools)}
                self._stop = asyncio.Event()
                self._ready.set_result(True)
                await self._stop.wait()
        except Exception as e:
            if not self._ready.done():
                self._ready.set_exception(e)
            raise

    def close(self) -> None:
        """Stop the 3 servers and the loop."""
        self.loop.call_soon_threadsafe(self._stop.set)
        self._served.result(timeout=30)
        self.loop.call_soon_threadsafe(self.loop.stop)

    def run(self, coro):
        """Run one coroutine on the agent's loop and wait for its result."""
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    def stream(self, booking: dict, next_input):
        """Run the graph until it pauses or ends. Yields (node, update) as each node
        finishes, then ("__end__", state), or ("__error__", exception)."""
        events = queue.Queue()                           # a thread-safe pipe from the loop to Gradio

        app = self.apps[booking["source"]]

        async def job():
            try:
                with use_trace(booking["trace_id"]):     # the router's model call goes in this trace
                    async for step in app.astream(next_input, booking["config"], stream_mode="updates"):
                        for node, update in step.items():
                            events.put((node, update))
                    events.put(("__end__", await app.aget_state(booking["config"])))
            except Exception as e:                       # BudgetExceeded, Ollama not running, ...
                events.put(("__error__", e))

        future = asyncio.run_coroutine_threadsafe(job(), self.loop)
        try:
            while True:
                try:
                    node, update = events.get(timeout=0.5)
                except queue.Empty:
                    if booking.get("cancelled"):         # set by the web page's Stop, or a newer booking
                        return
                    continue
                yield node, update
                if node in ("__end__", "__error__"):
                    return
        finally:
            future.cancel()                              # stopped early: cancel the model call too, so Ollama is free

    def take_seat(self, booking: dict) -> str:
        """For the demo: another customer holds the seat while you decide."""
        c = self.run(self.apps[DEMO].aget_state(booking["config"])).values["choice"]
        other = self.run(call(self.tools["hold_seat"], {"bus_id": c["bus_id"], "date": c["date"], "seat": c["seat"]}))
        return f"Another customer took {c['bus_id']} {c['seat']} while you decided ({other['hold_id']})."


def new_booking(text: str, source: str = DEMO) -> dict:
    trace_id = new_trace_id()
    return {"trace_id": trace_id, "source": source, "start": time.time(), "text": text, "waiting": False, "taken": False,
            "config": {"configurable": {"thread_id": trace_id},       # one graph thread per booking
                       "callbacks": [Tracer(trace_id)]}}


def finish(booking: dict, error: str | None = None) -> None:
    """Write the run span. The time includes the time you took to click."""
    if booking and not booking.get("finished"):
        end_trace(booking["trace_id"], "build6-ui" if booking["source"] == LIVE else "build4-ui", booking["start"], booking["text"], error)
        booking["finished"] = True


def describe(node: str, update: dict) -> str:
    """One short line about what a node did, for the chat."""
    update = update or {}
    messages = update.get("messages") or []
    last = messages[-1] if messages else None
    if node == "router":
        return f"{update.get('route')}, filters {update.get('filters', {})}"
    if node == "web_search" and update.get("results"):
        r = update["results"]
        return f"read {r['pages_read']} web pages, {r['found']} buses, {r['fits']} fit"
    if node == "answer":
        return "written by code from the facts"          # the answer itself comes next
    if node == "choose":
        return f"picked {update['pick']}" if update.get("pick") else "nothing fits"
    if node == "planner":
        return "\n".join(f"{i}. {step}" for i, step in enumerate(update.get("plan", []), 1))
    if node == "lookup":
        return f"{len(messages[2:])} reads in parallel, {update.get('lookup_seconds', 0)}s"
    if node == "agent" and last is not None and last.tool_calls:
        return "\n".join(f"calls {c['name']} {json.dumps(c['args'])}" for c in last.tool_calls)
    if node == "tools":
        return "\n".join(f"{m.name} -> {' '.join(m.text.split())[:100]}" for m in messages)
    if node == "critic":
        reason = f": {last.content}" if last is not None else ""
        return f"{update.get('verdict')} {update.get('choice')}{reason}"
    if node == "book":
        return f"held {update['hold_id']}" if update.get("hold_id") else f"FAILED: {last.content if last else ''}"
    if node == "notify":
        return "WhatsApp sent to your own phone"
    if node == "approve":
        return "you said yes" if update.get("approved") else "you said no"
    if last is not None:
        return last.content[-300:]
    return "done"


def trace_text(booking: dict | None) -> str:
    if not booking:
        return "The trace of your booking shows here: every node, model call, tool call and guard."
    try:
        return f"python -m busbuddy.report {booking['trace_id']}\n\n" + report.format_one(booking["trace_id"])
    except SystemExit:                                   # no span written yet
        return f"trace {booking['trace_id']}: waiting for the first step..."


def make_ui(agent: Agent | None) -> gr.Blocks:
    """The page. agent=None builds the page without starting anything (for the tests)."""

    def screen(chat, booking, buttons_on: bool):
        """Everything the page shows, in the order of OUTPUTS below."""
        on = gr.update(interactive=buttons_on)
        return chat, booking, on, on, trace_text(booking), ""

    def drive(chat, booking, next_input):
        """Run the graph from next_input and show each step until it pauses or ends."""
        yield screen(chat, booking, False)
        for node, update in agent.stream(booking, next_input):
            if node == "__interrupt__":
                continue
            if node == "__error__":
                chat.append({"role": "assistant", "content": f"Stopped: {type(update).__name__}: {update}"})
                finish(booking, f"{type(update).__name__}: {update}")
                yield screen(chat, booking, False)
                return
            if node == "__end__":
                if update.interrupts:                    # the graph waits at approve: show the buttons
                    booking["waiting"] = True
                    chat.append({"role": "assistant", "content": update.interrupts[0].value["question"]})
                    yield screen(chat, booking, True)
                else:
                    chat.append({"role": "assistant", "content": update.values["messages"][-1].content})
                    finish(booking)
                    yield screen(chat, booking, False)
                return
            chat.append({"role": "assistant", "content": describe(node, update), "metadata": {"title": node}})
            yield screen(chat, booking, False)

    def on_send(text, chat, booking, source):
        if not text.strip():
            yield screen(chat, booking, bool(booking and booking["waiting"]))
            return
        finish(booking, "replaced by a new booking")     # an unanswered booking ends here
        db.reset()                                       # every booking starts from the seed data
        booking = new_booking(text, source)
        chat = (chat or []) + [{"role": "user", "content": text}]
        yield from drive(chat, booking, {**(WEB_START_STATE if source == LIVE else START_STATE),
                                              "messages": [("user", text)]})

    def on_answer(yes: bool, chat, booking, taken: bool):
        if not booking or not booking["waiting"]:
            yield screen(chat, booking, False)
            return
        booking["waiting"] = False
        chat = chat + [{"role": "user", "content": "Yes, hold it" if yes else "No"}]
        if yes and taken and not booking["taken"]:       # the --taken demo, from a checkbox
            booking["taken"] = True
            chat.append({"role": "assistant", "content": agent.take_seat(booking),
                         "metadata": {"title": "another customer"}})
        yield from drive(chat, booking, Command(resume=yes))

    with gr.Blocks(title="BusBuddy") as page:
        gr.Markdown("# BusBuddy\nBook a bus in one message. It runs on a local model, so each step "
                    "takes 20 to 60 seconds. **Live web** finds real buses and gives you the link to book; "
                    "**Demo data** shows the full hold and pay flow on sample buses.")
        source = gr.Radio([LIVE, DEMO], value=LIVE, label="Where the buses come from")
        booking = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=520, label="Chat")
                text = gr.Textbox(placeholder=EXAMPLES[0], show_label=False, submit_btn=True)
                with gr.Row():
                    approve = gr.Button("Approve", variant="primary", interactive=False)
                    decline = gr.Button("Decline", interactive=False)
                taken = gr.Checkbox(label="Demo data only: another customer takes my seat while I decide")
                gr.Examples(EXAMPLES, inputs=text, label="Try")
            with gr.Column(scale=2):
                trace = gr.Code(trace_text(None), label="Trace (Stage 10)", language=None,
                                lines=30, interactive=False, wrap_lines=True)

        def on_approve(chat, booking, taken):
            yield from on_answer(True, chat, booking, taken)

        def on_decline(chat, booking, taken):
            yield from on_answer(False, chat, booking, taken)

        OUTPUTS = [chat, booking, approve, decline, trace, text]
        text.submit(on_send, [text, chat, booking, source], OUTPUTS)
        approve.click(on_approve, [chat, booking, taken], OUTPUTS)
        decline.click(on_decline, [chat, booking, taken], OUTPUTS)
    return page


def main() -> None:
    print("Starting the 3 MCP servers...")
    agent = Agent()
    print(f"[mcp] {len(agent.tools)} tools ready")
    try:
        make_ui(agent).launch(server_name="127.0.0.1", inbrowser=True)    # 127.0.0.1: only this Mac
    finally:                                                               # Ctrl+C
        agent.close()


if __name__ == "__main__":
    main()