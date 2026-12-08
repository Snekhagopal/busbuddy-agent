"""MCP server for WhatsApp messages."""
from mcp.server.fastmcp import FastMCP

from busbuddy import tools

mcp = FastMCP("whatsapp", log_level="WARNING")


@mcp.tool()
def send_whatsapp(phone: str, message: str) -> dict:
    """Send a WhatsApp message to the user's phone (+91 and 10 digits)."""
    return tools.send_whatsapp(phone, message)


if __name__ == "__main__":
    mcp.run()