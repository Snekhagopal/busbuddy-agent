"""Build 4: get the tools from the three MCP servers instead of importing tools.py.

One server process per server for the whole run (a "session").
Without sessions, the adapter starts a new process for EVERY tool call (~2 s each).
"""
import json
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

SERVERS = {"bus": "servers.bus_server",
           "payment": "servers.payment_server",
           "whatsapp": "servers.whatsapp_server"}


def server(module: str) -> dict:
    # env=dict(os.environ) passes BUSBUDDY_DB and BUSBUDDY_TODAY on to the server
    return {"command": sys.executable, "args": ["-m", module],
            "transport": "stdio", "env": dict(os.environ)}


@asynccontextmanager
async def open_tools(servers: dict = SERVERS):
    """Start the servers, yield {tool name: LangChain tool}, stop them at the end."""
    client = MultiServerMCPClient({name: server(module) for name, module in servers.items()})
    async with AsyncExitStack() as stack:        # closes every session when the block ends
        tools = {}
        for name in servers:
            session = await stack.enter_async_context(client.session(name))
            for t in await load_mcp_tools(session):
                tools[t.name] = t
        yield tools


async def call(tool, args: dict):
    """Run one MCP tool from plain code and get Python data back (dict or list).

    Passing a tool call (not just args) gives back a ToolMessage, which carries
    status="error" when the server raised an error.
    """
    msg = await tool.ainvoke({"type": "tool_call", "id": "code", "name": tool.name, "args": args})
    if msg.status == "error":
        raise ValueError(msg.text)
    if msg.artifact:                             # a list comes back as structured content
        return msg.artifact["structured_content"]["result"]
    return json.loads(msg.text)                  # a dict comes back as JSON text