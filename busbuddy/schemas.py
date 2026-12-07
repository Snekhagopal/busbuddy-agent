"""Tool descriptions for the model, in the format Ollama expects.

The model never sees our Python code. It only sees these names, descriptions
and parameter lists, so every description is a small prompt.
"""


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Build one tool definition (saves repeating the same nesting six times)."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TEXT = {"type": "string"}
BUS_ID = {"type": "string", "description": "A bus_id from search_buses, e.g. B101"}
DATE = {"type": "string", "description": "The travel day in the user's words, e.g. 'this Friday', or YYYY-MM-DD"}

TOOLS = [
    tool("search_buses",
         "Find buses between two cities on one day. Returns bus_id, operator, departs, ac, "
         "sleeper, price in rupees, rating and the exact date. Returns [] when nothing matches.",
         {"from_city": TEXT, "to_city": TEXT, "date": DATE,
          "ac": {"type": "boolean"}, "sleeper": {"type": "boolean"},
          "max_price": {"type": "integer", "description": "Highest price in rupees"}},
         ["from_city", "to_city", "date"]),
    tool("get_reviews",
         "Read passenger reviews of one bus. Always call this for every bus you might "
         "recommend: a cheap bus can have serious problems.",
         {"bus_id": BUS_ID}, ["bus_id"]),
    tool("get_seat_layout",
         "List every seat on one bus on one day, with type (window or aisle) and whether it is free.",
         {"bus_id": BUS_ID, "date": DATE}, ["bus_id", "date"]),
    tool("hold_seat",
         "Hold one free seat for 15 minutes. Call only after get_reviews and get_seat_layout "
         "for this bus. Returns a hold_id, or ok=false with error seat_taken.",
         {"bus_id": BUS_ID, "date": DATE, "seat": {"type": "string", "description": "e.g. 12U"}},
         ["bus_id", "date", "seat"]),
    tool("create_payment_link",
         "Create a payment link for a hold. hold_id must come from hold_seat. Never invent one.",
         {"hold_id": {"type": "string", "description": "e.g. H-7781, from hold_seat"}}, ["hold_id"]),
    tool("send_whatsapp",
         "Send a WhatsApp message to the user's phone (+91 and 10 digits).",
         {"phone": TEXT, "message": TEXT}, ["phone", "message"]),
]