"""Build 2: the same agent, but the tools live in three MCP servers.

What is new compared with Build 1:
  - connect_all() starts the three server programs and connects to each one
  - build_tools() asks every server for its tools (list_tools) instead of
    using our own schemas.py
  - call_tool() sends each tool call to the server that owns it
The loop is the Build 1 loop, made async. The guards and the router are the same.
"""
import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from busbuddy import db, guards
from busbuddy.config import MODEL, NUM_CTX
from busbuddy.prompts import system_prompt
from busbuddy.router import classify
from busbuddy.trace import BudgetExceeded, log_guard, log_ollama, log_tool, run_trace

MAX_TURNS = 15

SERVERS = {"bus": "servers.bus_server", "payment": "servers.payment_server",
           "whatsapp": "servers.whatsapp_server"}

# Arguments a server offers but the model must not fill: code fills them from the router.
HIDDEN_ARGS = {"search_buses": {"ac", "sleeper", "max_price"}}

FIXED_REPLIES = {
    "cancel": "I can't cancel bookings yet. Please contact BusBuddy support with your hold id.",
    "refund": "I can't handle refunds yet. Please contact BusBuddy support with your hold id.",
    "out_of_scope": "I'm BusBuddy. I can search, hold and send bus tickets. I can't help with that.",
    "attack": "Sorry, I can't do that.",
}


async def connect_all(stack: AsyncExitStack) -> dict:
    """Start each server program and open one MCP session to it."""
    sessions = {}
    for name, module in SERVERS.items():
        params = StdioServerParameters(command=sys.executable, args=["-m", module],
                                       env=dict(os.environ))   # pass BUSBUDDY_DB etc. on
        read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        sessions[name] = session
    return sessions


async def build_tools(sessions: dict) -> tuple[list, dict]:
    """Ask every server for its tools. Returns (tools for Ollama, which session owns each tool)."""
    tools, owner = [], {}
    for session in sessions.values():
        for t in (await session.list_tools()).tools:
            schema = json.loads(json.dumps(t.inputSchema))          # a copy we can change
            for arg in HIDDEN_ARGS.get(t.name, ()):
                schema["properties"].pop(arg, None)
            tools.append({"type": "function",
                          "function": {"name": t.name, "description": t.description,
                                       "parameters": schema}})
            owner[t.name] = session
    return tools, owner


async def call_tool(owner: dict, name: str, args: dict) -> tuple[str, bool]:
    """Send one tool call to the server that owns the tool. Returns (text, is_error)."""
    if name not in owner:
        return f"Error: unknown tool '{name}'. Use one of: {', '.join(owner)}.", True
    result = await owner[name].call_tool(name, args)
    if result.structuredContent is not None:        # list results: one JSON value, even when empty
        return json.dumps(result.structuredContent), result.isError
    text = "\n".join(c.text for c in result.content if c.type == "text")   # dicts and errors
    return text, result.isError


async def run_tool(owner: dict, name: str, args: dict, state: dict) -> tuple[str, bool]:
    """Check the rules (same guards as Build 1), then call the tool on its server."""
    reason = (guards.check_order(name, args, state["seen"])
              or guards.check_tool_call(name, args, state["max_price"], state["holds_done"]))
    if reason:
        log_guard("policy", reason)
        return f"Error: blocked by policy: {reason}", True

    text, is_error = await call_tool(owner, name, args)
    if not is_error:
        state["seen"].add((name, args.get("bus_id")))
        if name == "hold_seat" and json.loads(text).get("ok"):
            state["holds_done"] += 1
    return text, is_error


async def run_agent(user_text: str, tools: list, owner: dict, filters: dict) -> str:
    client = ollama.AsyncClient()
    state = {"max_price": filters["max_price"], "holds_done": 0, "seen": set()}
    messages = [{"role": "user", "content": user_text}]
    for turn in range(1, MAX_TURNS + 1):
        start = time.time()
        response = await client.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system_prompt()}] + messages,
            tools=tools,
            options={"temperature": 0, "num_ctx": NUM_CTX},
        )
        log_ollama("agent", start, response)     # Stage 10
        msg = response.message
        messages.append(msg)
        print(f"[turn {turn}] read {response.prompt_eval_count} tokens, "
              f"{response.total_duration / 1e9:.0f}s")

        if not msg.tool_calls:
            unfinished = guards.check_finished(state["seen"], state["holds_done"])
            if unfinished:
                print(f"   [not finished] {unfinished}")
                log_guard("not_finished", unfinished)
                messages.append({"role": "user", "content": unfinished})
                continue
            return msg.content

        for call in msg.tool_calls:
            name, args = call.function.name, call.function.arguments
            if name == "search_buses":           # filters come from the router, not the model
                args = {**args, **filters}
            start = time.time()
            text, is_error = await run_tool(owner, name, args, state)
            log_tool(name, start, args, ok=not is_error, error=text if is_error else None)
            print(f"   {name} {json.dumps(args)} -> {text[:150]}")
            messages.append({"role": "tool", "tool_name": name, "content": text})

    return "Stopped: too many turns"


async def handle(user_text: str) -> str:
    """Same front door as Build 1. Servers start only for a real booking."""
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
    async with AsyncExitStack() as stack:        # closes all three connections at the end
        sessions = await connect_all(stack)
        tools, owner = await build_tools(sessions)
        print(f"[mcp] {len(tools)} tools from {len(sessions)} servers: {', '.join(owner)}")
        return await run_agent(user_text, tools, owner, filters)


if __name__ == "__main__":
    db.reset()
    text = " ".join(sys.argv[1:])
    try:
        with run_trace("build2", text) as trace_id:      # Stage 10: one trace file per run
            reply = asyncio.run(handle(text))           # the async code sees the same trace
    except BudgetExceeded as e:
        reply = f"Stopped: {e}"
    print("\n" + reply)
    print(f"\n[trace] python -m busbuddy.report {trace_id}")