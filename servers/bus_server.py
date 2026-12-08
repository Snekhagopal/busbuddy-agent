"""MCP server for the bus company: search, reviews, seats and holds.

A thin wrapper: every tool just calls the same function in busbuddy/tools.py.
FastMCP builds each tool's JSON schema from the type hints, and its
description from the docstring, so the docstrings are prompts for the model.
Never print() in a server: stdout is the MCP channel.

The three READ tools are async and run in a thread, so one server can answer
many reads at the same time. A plain def tool blocks the server while it runs.
hold_seat stays a plain def on purpose: writes go one at a time.
"""
import asyncio
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from busbuddy import tools

mcp = FastMCP("bus", log_level="WARNING")      # WARNING: no line per request

BusId = Annotated[str, Field(description="A bus_id from search_buses, e.g. B101")]
Day = Annotated[str, Field(description="The travel day in the user's words, e.g. 'this Friday', or YYYY-MM-DD")]


@mcp.tool()
async def search_buses(from_city: str, to_city: str, date: Day,
                       ac: bool | None = None, sleeper: bool | None = None,
                       max_price: int | None = None) -> list[dict]:
    """Find buses between two cities on one day. Optional filters: ac, sleeper, max_price
    in rupees. Returns bus_id, operator, departs, ac, sleeper, price in rupees, rating and
    the exact date. Returns [] when nothing matches."""
    return await asyncio.to_thread(tools.search_buses, from_city, to_city, date, ac, sleeper, max_price)


@mcp.tool()
async def get_reviews(bus_id: BusId) -> dict:
    """Read passenger reviews of one bus. Always call this for every bus you might
    recommend: a cheap bus can have serious problems."""
    return await asyncio.to_thread(tools.get_reviews, bus_id)


@mcp.tool()
async def get_seat_layout(bus_id: BusId, date: Day) -> dict:
    """List every seat on one bus on one day, with type (window or aisle) and whether it is free."""
    return await asyncio.to_thread(tools.get_seat_layout, bus_id, date)


@mcp.tool()
def hold_seat(bus_id: BusId, date: Day,
              seat: Annotated[str, Field(description="e.g. 12U")]) -> dict:
    """Hold one free seat for 15 minutes. Call only after get_reviews and get_seat_layout
    for this bus. Returns a hold_id, or ok=false with error seat_taken."""
    return tools.hold_seat(bus_id, date, seat)


if __name__ == "__main__":
    mcp.run()          # stdio: the agent starts this program and talks over stdin/stdout