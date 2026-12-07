"""Build 1: the agent loop, written by hand. No framework.

The model decides which tool to call; this code runs the tool and sends the
result back, until the model answers without asking for a tool.
"""
import json
import sys

import ollama

from busbuddy import db, tools
from busbuddy.config import MODEL, NUM_CTX
from busbuddy.prompts import system_prompt
from busbuddy.schemas import TOOLS

MAX_TURNS = 15

# Tool name the model uses -> the Python function that does the work
TOOL_FUNCTIONS = {
    "search_buses": tools.search_buses,
    "get_reviews": tools.get_reviews,
    "get_seat_layout": tools.get_seat_layout,
    "hold_seat": tools.hold_seat,
    "create_payment_link": tools.create_payment_link,
    "send_whatsapp": tools.send_whatsapp,
}


def call_llm(messages: list) -> ollama.ChatResponse:
    """Send the whole conversation to the model once and get its next message."""
    return ollama.chat(
        model=MODEL,
        messages=[{"role": "system", "content": system_prompt()}] + messages,
        tools=TOOLS,
        options={"temperature": 0, "num_ctx": NUM_CTX},
    )


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    """Run one tool. Return (text for the model, is_error). Never crashes the loop."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return f"Error: unknown tool '{name}'. Use one of: {', '.join(TOOL_FUNCTIONS)}.", True
    try:
        result = function(**args)
    except (ValueError, TypeError) as e:        # TypeError: the model invented an argument
        return f"Error: {e}", True
    return json.dumps(result), False


def run_agent(user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    for turn in range(1, MAX_TURNS + 1):
        response = call_llm(messages)
        msg = response.message
        messages.append(msg)                     # the whole message, tool calls included
        print(f"[turn {turn}] read {response.prompt_eval_count} tokens, "
              f"{response.total_duration / 1e9:.0f}s")

        if not msg.tool_calls:                   # no tool asked for: this is the final answer
            return msg.content

        for call in msg.tool_calls:              # the model may ask for several tools at once
            name, args = call.function.name, call.function.arguments
            text, is_error = run_tool(name, args)
            print(f"   {name} {json.dumps(args)} -> {text[:150]}")
            messages.append({"role": "tool", "tool_name": name, "content": text})

    return "Stopped: too many turns"


if __name__ == "__main__":
    db.reset()                                   # every demo run starts from the seed data
    print("\n" + run_agent(" ".join(sys.argv[1:])))