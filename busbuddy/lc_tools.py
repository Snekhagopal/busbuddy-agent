"""The three READ tools, wrapped for LangChain / LangGraph.

Build 3 gives the model only these. Holding a seat, the payment link and
WhatsApp happen in plain code nodes after the critic accepts.
The docstring is the description the model reads; Field(description=...)
describes one argument.
"""
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import Field

from busbuddy import tools

BusId = Annotated[str, Field(description="A bus_id from search_buses, e.g. B101")]
Day = Annotated[str, Field(description="The travel day in the user's words, e.g. 'this Friday', or YYYY-MM-DD")]


@tool
def search_buses(from_city: str, to_city: str, date: Day,
                 filters: Annotated[dict, InjectedState("filters")]) -> list[dict]:
    """Find buses between two cities on one day. The app adds the user's AC, sleeper and
    budget filters itself. Returns bus_id, operator, departs, ac, sleeper, price in rupees,
    rating and the exact date. Returns [] when nothing matches."""
    # filters comes from the graph state (the router), not from the model:
    # InjectedState hides it from the schema the model sees.
    return tools.search_buses(from_city, to_city, date, **filters)


@tool
def get_reviews(bus_id: BusId) -> dict:
    """Read passenger reviews of one bus. Always call this for every bus you might
    recommend: a cheap bus can have serious problems."""
    return tools.get_reviews(bus_id)


@tool
def get_seat_layout(bus_id: BusId, date: Day) -> dict:
    """List every seat on one bus on one day, with type (window or aisle) and whether it is free."""
    return tools.get_seat_layout(bus_id, date)


READ_TOOLS = [search_buses, get_reviews, get_seat_layout]