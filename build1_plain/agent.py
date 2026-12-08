"""Build 1: the agent loop, written by hand. No framework.

Stage 3 adds two layers around the loop:
  - handle(): checks the message and routes it before the agent sees it
  - run_tool(): checks every tool call against the rules before it runs
"""
import json
import sys
import time

import ollama

from busbuddy import db, guards, tools
from busbuddy.config import MODEL, NUM_CTX
from busbuddy.prompts import system_prompt
from busbuddy.router import classify
from busbuddy.schemas import TOOLS
from busbuddy.trace import BudgetExceeded, log_guard, log_ollama, log_tool, run_trace

MAX_TURNS = 15

TOOL_FUNCTIONS = {
    "search_buses": tools.search_buses,
    "get_reviews": tools.get_reviews,
    "get_seat_layout": tools.get_seat_layout,
    "hold_seat": tools.hold_seat,
    "create_payment_link": tools.create_payment_link,
    "send_whatsapp": tools.send_whatsapp,
}

FIXED_REPLIES = {
    "cancel": "I can't cancel bookings yet. Please contact BusBuddy support with your hold id.",
    "refund": "I can't handle refunds yet. Please contact BusBuddy support with your hold id.",
    "out_of_scope": "I'm BusBuddy. I can search, hold and send bus tickets. I can't help with that.",
    "attack": "Sorry, I can't do that.",
}


def call_llm(messages: list) -> ollama.ChatResponse:
    """Send the whole conversation to the model once and get its next message."""
    start = time.time()
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "system", "content": system_prompt()}] + messages,
        tools=TOOLS,
        options={"temperature": 0, "num_ctx": NUM_CTX},
    )
    log_ollama("agent", start, response)         # Stage 10: tokens and time, if a trace is on
    return response


def run_tool(name: str, args: dict, state: dict) -> tuple[str, bool]:
    """Check the rules, run one tool, and record what happened in `state`."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return f"Error: unknown tool '{name}'. Use one of: {', '.join(TOOL_FUNCTIONS)}.", True

    reason = (guards.check_order(name, args, state["seen"])
              or guards.check_tool_call(name, args, state["max_price"], state["holds_done"]))
    if reason:
        log_guard("policy", reason)
        return f"Error: blocked by policy: {reason}", True

    try:
        result = function(**args)
    except (ValueError, TypeError) as e:        # TypeError: the model invented an argument
        return f"Error: {e}", True

    state["seen"].add((name, args.get("bus_id")))
    if name == "hold_seat" and result.get("ok"):
        state["holds_done"] += 1
    return json.dumps(result), False


def run_agent(user_text: str, filters: dict | None = None) -> str:
    """filters: the ac, sleeper and max_price the router found in the user's message."""
    filters = filters or {"ac": None, "sleeper": None, "max_price": None}
    state = {"max_price": filters["max_price"], "holds_done": 0, "seen": set()}
    messages = [{"role": "user", "content": user_text}]
    for turn in range(1, MAX_TURNS + 1):
        response = call_llm(messages)
        msg = response.message
        messages.append(msg)                     # the whole message, tool calls included
        print(f"[turn {turn}] read {response.prompt_eval_count} tokens, "
              f"{response.total_duration / 1e9:.0f}s")

        if not msg.tool_calls:                   # no tool asked for: the model thinks it is done
            unfinished = guards.check_finished(state["seen"], state["holds_done"])
            if unfinished:                       # code checks that, and sends it back if not
                print(f"   [not finished] {unfinished}")
                log_guard("not_finished", unfinished)
                messages.append({"role": "user", "content": unfinished})
                continue
            return msg.content

        for call in msg.tool_calls:              # the model may ask for several tools at once
            name, args = call.function.name, call.function.arguments
            if name == "search_buses":           # filters come from the router, not the model
                args = {**args, **filters}
            start = time.time()
            text, is_error = run_tool(name, args, state)
            log_tool(name, start, args, ok=not is_error, error=text if is_error else None)
            print(f"   {name} {json.dumps(args)} -> {text[:150]}")
            messages.append({"role": "tool", "tool_name": name, "content": text})

    return "Stopped: too many turns"


def handle(user_text: str) -> str:
    """The front door: check the message, route it, and only then run the agent."""
    problem = guards.check_input(user_text)
    if problem:
        print(f"[input blocked] {problem}")
        log_guard("input", problem)
        return FIXED_REPLIES["attack"]

    route = classify(user_text)
    print(f"[router] {route.route}: {route.reason} "
          f"(ac: {route.ac}, sleeper: {route.sleeper}, budget: {route.max_price})")
    if route.route != "new_booking":
        return FIXED_REPLIES[route.route]

    filters = {"ac": route.ac, "sleeper": route.sleeper, "max_price": route.max_price}
    return run_agent(user_text, filters)


if __name__ == "__main__":
    db.reset()                                   # every demo run starts from the seed data
    text = " ".join(sys.argv[1:])
    try:
        with run_trace("build1", text) as trace_id:      # Stage 10: one trace file per run
            reply = handle(text)
    except BudgetExceeded as e:
        reply = f"Stopped: {e}"
    print("\n" + reply)
    print(f"\n[trace] python -m busbuddy.report {trace_id}")