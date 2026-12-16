"""The bridge between the Next.js page (frontend/) and the agent.

    python -m api.server          # http://127.0.0.1:8000, only for this Mac

It reuses the Agent from ui/app.py, which already runs Build 6 (live web) and Build 4
(demo data), and sends each step to the page as it finishes: one JSON object per line.

The page also gets the full list of buses, right away, so there is something to look at
while the model thinks. To share one web search between that list and the agent, the live
agent gets search_web_buses as a plain function here instead of through its MCP server.
"""
import json
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.tools import tool
from langgraph.types import Command
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from build3_graph.graph import START_STATE
from build6_web.graph import WEB_START_STATE
from build6_web.graph import build as build_web
from busbuddy import db, tools, web
from ui.app import DEMO, LIVE, Agent, describe, finish, new_booking

waiting: dict[str, dict] = {}            # bookings that wait for a yes or no, by id
running: dict[str, dict] = {}            # bookings whose graph is running now, by id


def stop_all(reason: str) -> None:
    """Stop every running booking and forget the ones waiting for an answer."""
    for booking in list(running.values()):
        booking["cancelled"] = True                      # Agent.stream sees this within half a second
        finish(booking, reason)
    while waiting:
        finish(waiting.popitem()[1], reason)


@tool
def search_web_buses(from_city: str, to_city: str, date: str, ac: bool | None = None, sleeper: bool | None = None,
                     max_price: int | None = None, time_of_day: str | None = None, cheapest: bool = False) -> dict:
    """Search bus sites on the web for buses between two cities."""
    try:
        # AC and sleeper are filtered here, not in the web query, so every search on a route is the same one
        r = web.search_web_buses(from_city, to_city, date, None, None, max_price, time_of_day, cheapest, limit=1000)
    except web.WebSearchError as e:
        raise ValueError(str(e))
    fits = [b for b in r["buses"] if (ac is None or b["ac"] == ac) and (sleeper is None or b["sleeper"] == sleeper)]
    return {**r, "fits": len(fits), "buses": [{**b, "id": f"W{i}"} for i, b in enumerate(fits[:8], 1)]}


def key(bus: dict) -> str:
    """The same bus has the same key in the full list and in the agent's short list."""
    return bus.get("bus_id") or f"{bus['operator']}|{bus['departs']}|{bus['ac']}|{bus['sleeper']}"


def every_bus(live: bool, from_city: str, to_city: str, day: str) -> dict:
    """All buses on the route, for the page. Raises ValueError or WebSearchError."""
    if live:
        r = web.search_web_buses(from_city, to_city, day, limit=1000)
        buses, date = r["buses"], r["date"]
    else:
        buses = [{**b, "reviews": tools.get_reviews(b["bus_id"])["reviews"]}
                 for b in tools.search_buses(from_city, to_city, day)]
        date = buses[0]["date"] if buses else ""
    return {"type": "buses", "from": from_city, "to": to_city, "date": date,
            "buses": [{**b, "key": key(b)} for b in buses]}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = Agent()            # starts the MCP servers once
    app.state.agent.apps[LIVE] = build_web({"search_web_buses": search_web_buses})
    yield
    app.state.agent.close()


app = FastAPI(lifespan=lifespan)
# Only answer requests for this computer's own name, so other websites cannot reach the agent.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


class Book(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    mode: Literal["live", "demo"] = "live"
    from_city: str = Field("", max_length=40)            # from the search bar: the list can start at once
    to_city: str = Field("", max_length=40)
    day: str = Field("", max_length=40)


class Answer(BaseModel):
    id: str
    yes: bool
    seat: str = ""                       # the user may pick another free seat on the same bus


def seat_facts(choice: dict) -> dict:
    """The demo bus and seat the agent wants to hold, with the whole seat map."""
    layout = tools.get_seat_layout(choice["bus_id"], choice["date"])
    return {"key": choice["bus_id"], "seat": choice["seat"], "date": layout["date"], "seats": layout["seats"]}


def events(booking: dict, next_input, early: dict | None = None) -> Iterator[dict]:
    """Run the graph and turn what each node did into small events for the page."""
    live, listed = booking["source"] == LIVE, False
    booking["cancelled"] = False
    running[booking["trace_id"]] = booking
    try:
        yield from run_graph(booking, next_input, early, live, listed)
    finally:
        running.pop(booking["trace_id"], None)


def run_graph(booking: dict, next_input, early: dict | None, live: bool, listed: bool) -> Iterator[dict]:
    if early:
        try:
            yield every_bus(live, **early)
            listed = True
        except (ValueError, web.WebSearchError):
            pass                                         # the agent meets the same problem and explains it
    options = {}
    for node, update in app.state.agent.stream(booking, next_input):
        if node == "__interrupt__":
            continue
        if node == "__error__":
            reason = f"{type(update).__name__}: {update}"
            finish(booking, reason)
            yield {"type": "error", "text": reason}
        elif node == "__end__" and update.interrupts:
            booking["choice"] = update.values["choice"]
            waiting[booking["trace_id"]] = booking
            yield {"type": "approve", "id": booking["trace_id"], **seat_facts(booking["choice"])}
        elif node == "__end__":
            finish(booking)
            yield {"type": "done", "text": update.values["messages"][-1].content,
                   "hold_id": update.values.get("hold_id", "")}
        else:
            update = update or {}
            yield {"type": "step", "node": node, "detail": describe(node, update)}
            trip = update.get("trip")
            if trip:
                yield {"type": "understood", **update["filters"], "time_of_day": web.part_of_day(booking["text"])}
                if not listed and all(trip.values()):    # typed in words: now we know the route
                    try:
                        yield every_bus(live, trip["from_city"], trip["to_city"], trip["date_text"])
                    except (ValueError, web.WebSearchError):
                        pass
            if update.get("results"):
                options = {b["id"]: b for b in update["results"]["buses"]}
                yield {"type": "compared", "fits": update["results"]["fits"], "found": update["results"]["found"]}
            if update.get("pick"):
                yield {"type": "pick", "key": key(options[update["pick"]])}


def stream(booking: dict, next_input, early: dict | None = None) -> StreamingResponse:
    lines = (json.dumps(event) + "\n" for event in events(booking, next_input, early))
    return StreamingResponse(lines, media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


@app.post("/book")
def book(request: Book) -> StreamingResponse:
    stop_all("replaced by a new booking")                # one booking at a time: the old one stops here
    db.reset()                                           # every booking starts from the seed data
    live = request.mode == "live"
    start = WEB_START_STATE if live else START_STATE
    early = {"from_city": request.from_city, "to_city": request.to_city, "day": request.day}
    return stream(new_booking(request.text, LIVE if live else DEMO), {**start, "messages": [("user", request.text)]},
                  early if all(early.values()) else None)


@app.post("/cancel")
def cancel() -> dict:
    stop_all("stopped by the user")
    return {"stopped": True}


@app.post("/answer")
def answer(request: Answer) -> StreamingResponse:
    booking = waiting.pop(request.id, None)
    if booking is None:
        raise HTTPException(404, "This booking is no longer waiting. Search again.")
    choice = booking["choice"]
    if request.yes and request.seat and request.seat != choice["seat"]:
        free = [s["seat"] for s in seat_facts(choice)["seats"] if s["free"]]
        if request.seat not in free:
            waiting[request.id] = booking
            raise HTTPException(409, "That seat is not free. Choose another one.")
        choice = {**choice, "seat": request.seat}
    return stream(booking, Command(resume=request.yes, update={"choice": choice}))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
