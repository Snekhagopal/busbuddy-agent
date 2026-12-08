"""The 6 tools BusBuddy can use. Plain Python functions: no LLM in here.

Every bus runs every day. Seats are taken per bus *and* date, so holding
12U on Friday does not take 12U on Saturday.
A tool raises ValueError for bad input; the agent loop turns that into an
error message the model can read and fix.
"""
import re
from datetime import date

from busbuddy import db
from busbuddy.config import today
from busbuddy.dates import resolve_date
import os
import re
import time
from datetime import date

CITY_NAMES = {"bengaluru": "bangalore", "madras": "chennai"}   # other names people use


def _city(name: str) -> str:
    n = name.strip().lower()
    return CITY_NAMES.get(n, n)


def _day(date_text: str) -> date:
    """Turn the date words into a real date, or raise a clear error for the model."""
    day = resolve_date(date_text)
    if day is None:
        raise ValueError(f"Could not understand the date '{date_text}'. Ask the user for the exact date.")
    if day < today():
        raise ValueError(f"{day.isoformat()} is in the past. Ask the user for a future date.")
    return day


def _bus(data: dict, bus_id: str) -> dict:
    for bus in data["buses"]:
        if bus["bus_id"] == bus_id:
            return bus
    raise ValueError(f"Unknown bus_id '{bus_id}'. Use a bus_id from search_buses.")


def search_buses(from_city: str, to_city: str, date: str,
                 ac: bool | None = None, sleeper: bool | None = None,
                 max_price: int | None = None) -> list[dict]:
    """Buses from one city to another on one day. `date` can be words like 'this Friday'."""
    data = db.load()
    day = _day(date)
    found = []
    for bus in data["buses"]:
        if _city(bus["from"]) != _city(from_city) or _city(bus["to"]) != _city(to_city):
            continue
        if ac is not None and bus["ac"] != ac:
            continue
        if sleeper is not None and bus["sleeper"] != sleeper:
            continue
        if max_price is not None and bus["price"] > max_price:
            continue
        found.append({**bus, "date": day.isoformat()})
    return found

def _slow() -> None:
    """With SLOW_TOOLS=1, reads take 1 second, like a real API. Used to time parallel reads."""
    if os.environ.get("SLOW_TOOLS") == "1":
        time.sleep(1)


def get_reviews(bus_id: str) -> dict:
    _slow()
    data = db.load()
    _bus(data, bus_id)                                   # raises if the bus does not exist
    reviews = data["reviews"].get(bus_id, [])
    return {"bus_id": bus_id, "count": len(reviews), "reviews": reviews}


def get_seat_layout(bus_id: str, date: str) -> dict:
    """Every seat on this bus on this day, with its type and whether it is free."""
    _slow()
    data = db.load()
    _bus(data, bus_id)
    day = _day(date).isoformat()
    taken = data["taken"].get(f"{bus_id}|{day}", [])
    seats = [{**s, "free": s["seat"] not in taken} for s in data["seats"][bus_id]]
    return {"bus_id": bus_id, "date": day, "seats": seats}


def hold_seat(bus_id: str, date: str, seat: str) -> dict:
    """Hold one seat for 15 minutes. Returns ok=False with error 'seat_taken' if someone was faster."""
    data = db.load()
    bus = _bus(data, bus_id)
    day = _day(date).isoformat()
    if seat not in [s["seat"] for s in data["seats"][bus_id]]:
        raise ValueError(f"Bus {bus_id} has no seat '{seat}'. Use get_seat_layout.")
    key = f"{bus_id}|{day}"
    if seat in data["taken"].get(key, []):
        return {"ok": False, "error": "seat_taken"}
    data["taken"].setdefault(key, []).append(seat)
    hold_id = f"H-{7781 + len(data['holds'])}"
    data["holds"][hold_id] = {"bus_id": bus_id, "date": day, "seat": seat, "price": bus["price"]}
    db.save(data)
    return {"ok": True, "hold_id": hold_id, "bus_id": bus_id, "date": day, "seat": seat,
            "price": bus["price"], "expires_in_min": 15}


def create_payment_link(hold_id: str) -> dict:
    data = db.load()
    hold = data["holds"].get(hold_id)
    if hold is None:
        raise ValueError(f"Unknown hold_id '{hold_id}'. Call hold_seat first and use its hold_id.")
    return {"hold_id": hold_id, "amount": hold["price"], "url": f"https://pay.busbuddy.example/{hold_id}"}


def send_whatsapp(phone: str, message: str) -> dict:
    if not re.fullmatch(r"\+91\d{10}", phone):
        raise ValueError("Phone must be +91 followed by 10 digits.")
    data = db.load()
    data["messages"].append({"to": phone, "message": message})
    db.save(data)
    return {"sent": True, "to": phone, "message_id": f"WA-{len(data['messages'])}"}