"""Start the real server programs and talk MCP to them. No model calls."""
import json
import os
import sys
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from build2_mcp.agent import build_tools, call_tool, connect_all

FRI = "2026-12-11"


def params(module: str) -> StdioServerParameters:
    # env=dict(os.environ) passes BUSBUDDY_DB on, so the server uses the test's database
    return StdioServerParameters(command=sys.executable, args=["-m", module], env=dict(os.environ))


async def test_bus_server():
    async with stdio_client(params("servers.bus_server")) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            assert names == {"search_buses", "get_reviews", "get_seat_layout", "hold_seat"}

            first = await session.call_tool("hold_seat", {"bus_id": "B101", "date": FRI, "seat": "12U"})
            assert json.loads(first.content[0].text)["hold_id"] == "H-7781"
            again = await session.call_tool("hold_seat", {"bus_id": "B101", "date": FRI, "seat": "12U"})
            assert json.loads(again.content[0].text)["error"] == "seat_taken"

            bad = await session.call_tool("get_reviews", {"bus_id": "B999"})
            assert bad.isError and "B999" in bad.content[0].text


async def test_payment_server():
    async with stdio_client(params("servers.payment_server")) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            bad = await session.call_tool("create_payment_link", {"hold_id": "H-0000"})
            assert bad.isError and "hold_seat first" in bad.content[0].text


async def test_agent_side_helpers():
    async with AsyncExitStack() as stack:
        sessions = await connect_all(stack)
        tools, owner = await build_tools(sessions)
        assert len(tools) == 6 and set(sessions) == {"bus", "payment", "whatsapp"}

        search = next(t for t in tools if t["function"]["name"] == "search_buses")
        assert set(search["function"]["parameters"]["properties"]) == {"from_city", "to_city", "date"}

        text, is_error = await call_tool(owner, "search_buses",
                                         {"from_city": "Chennai", "to_city": "Delhi", "date": FRI})
        assert not is_error and json.loads(text) == {"result": []}

        text, is_error = await call_tool(owner, "send_whatsapp", {"phone": "12345", "message": "hi"})
        assert is_error and "+91" in text


async def test_server_writes_to_the_test_db():
    async with stdio_client(params("servers.whatsapp_server")) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            await session.call_tool("send_whatsapp", {"phone": "+919876543210", "message": "hi"})
    from busbuddy import db
    assert db.load()["messages"][-1]["message"] == "hi"     # the server used OUR db file