"""MCP server for payments. It can create a link; it can never take money."""
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from busbuddy import tools

mcp = FastMCP("payment", log_level="WARNING")


@mcp.tool()
def create_payment_link(
        hold_id: Annotated[str, Field(description="e.g. H-7781, from hold_seat")]) -> dict:
    """Create a payment link for a hold. hold_id must come from hold_seat. Never invent one."""
    return tools.create_payment_link(hold_id)


if __name__ == "__main__":
    mcp.run()