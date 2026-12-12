"""MCP server for live bus search on the web. Read only: it can not hold or pay."""
import asyncio
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from busbuddy import web

mcp = FastMCP("web", log_level="WARNING")


@mcp.tool()
async def search_web_buses(from_city: str, to_city: str,
                           date: Annotated[str, Field(description="The travel day in the user's words, or YYYY-MM-DD")],
                           ac: bool | None = None, sleeper: bool | None = None,
                           max_price: int | None = None, time_of_day: str | None = None,
                           cheapest: bool = False) -> dict:
    """Search bus sites on the web for buses between two cities. Returns operator, departure,
    fare, rating and a booking link. Fares are the ones listed today, not a quote."""
    return await asyncio.to_thread(web.search_web_buses, from_city, to_city, date, ac, sleeper,
                                   max_price, time_of_day, cheapest)


if __name__ == "__main__":
    mcp.run()
