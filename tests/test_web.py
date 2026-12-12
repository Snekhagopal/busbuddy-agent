"""Build 6: reading bus pages and answering. No internet and no model: the cards below are
the text of real cards, and the web is replaced with a fake one."""
import asyncio

import pytest

from build6_web import graph
from busbuddy import web

MMT = "GREEN EXPRESS A/C Sleeper (2+1) 22 Seats 13 Window Seats 11:15 PM 6h 10m 05:25 AM 4.9 177 ratings ₹ 909 onwards"
ABHI = ("Surya Transport AD Bharat Benz AC Sleeper (2 + 1) Starts from Chennai 4.8 93 8 Single Berths Save ₹204 "
        "₹ 1549 23:00 06h.45m 05:45 From ₹ 1345 25 Seats Flash Offer : ₹154 off per seat! Extra ₹50 off.")
EMT = "Sri Sms Travels 4.5/5 Non A/C, Seater 19:45 8h : 30m 04:15 24 ₹549"
URL = "https://www.easemytrip.com/bus/chennai-to-bangalore-bus-tickets/"


def bus(operator, departs="22:00", ac=True, sleeper=True, price=800, rating=None):
    return {"operator": operator, "departs": departs, "ac": ac, "sleeper": sleeper, "price": price,
            "rating": rating, "site": "easemytrip.com", "url": URL}


@pytest.fixture
def fake_web(monkeypatch):
    buses = [bus("Good", price=900, rating=4.8), bus("Cheap", price=500, rating=3.0),
             bus("Day", departs="09:00"), bus("Seats", sleeper=False), bus("Dear", price=2000, rating=5.0)]
    monkeypatch.setattr(web, "live_buses", lambda *a: (2, buses))


def test_reads_real_cards():
    assert web.read_card(MMT) == {"operator": "GREEN EXPRESS", "departs": "23:15", "ac": True,
                                  "sleeper": True, "price": 909, "rating": 4.9}
    assert web.read_card(ABHI) == {"operator": "Surya Transport", "departs": "23:00", "ac": True,
                                   "sleeper": True, "price": 1345, "rating": 4.8}      # not 1549, 204 or 154
    assert web.read_card(EMT) == {"operator": "Sri Sms Travels", "departs": "19:45", "ac": False,
                                  "sleeper": False, "price": 549, "rating": None}      # 4.5/5 is on every card


def test_things_that_are_not_one_bus_are_skipped():
    assert web.read_card("Book AC Sleeper buses. The journey takes around 07:04 hours, from ₹900") is None
    assert web.read_card("FlixBus AC Seater/Sleeper ₹237 07h 35m – 08h 50m 21:20 22:50 Chennai") is None


def test_page_gives_one_row_per_card():
    page = f"<title>Chennai to Bengaluru Bus</title><div><div><p>{MMT}</p></div><div>{ABHI}</div></div>"
    title, buses = web.read_page(page)
    assert title.startswith("Chennai") and [b["price"] for b in buses] == [909, 1345]


def test_route_needs_the_right_direction():
    assert web.is_route("Chennai-to-Bengaluru bus", "chennai", "Bangalore")
    assert not web.is_route("Chennai to Bengaluru bus", "Bangalore", "Chennai")


def test_only_known_sites_over_https():
    assert web.allowed_site(URL)
    for bad in ("http://www.redbus.in/x", "https://redbus.in.evil.com/x", "https://notredbus.in/", "file:///etc/passwd"):
        assert not web.allowed_site(bad)


def test_filters_and_order(fake_web):
    ask = dict(ac=True, sleeper=True, max_price=1200, time_of_day="night")
    r = web.search_web_buses("Chennai", "Bangalore", "this Friday", **ask)
    assert r["date"] == "2026-12-11" and [b["operator"] for b in r["buses"]] == ["Good", "Cheap"]
    r = web.search_web_buses("Chennai", "Bangalore", "this Friday", **ask, cheapest=True)
    assert [b["operator"] for b in r["buses"]] == ["Cheap", "Good"]
    r = web.search_web_buses("Chennai", "Bangalore", "this Friday", max_price=100)
    assert r["buses"] == [] and r["others"][0]["operator"] == "Cheap"


def test_past_date_is_refused_before_any_search():
    with pytest.raises(ValueError, match="past"):
        web.search_web_buses("Chennai", "Bangalore", "2026-12-01")


def test_a_failed_search_is_not_no_buses(monkeypatch):
    monkeypatch.setattr(web, "_cache", {})
    monkeypatch.setattr(web, "find_pages", lambda *a: ([URL], False))
    monkeypatch.setattr(web, "read_buses", lambda *a: None)
    with pytest.raises(web.WebSearchError):
        web.live_buses("Chennai", "Bangalore")


def state(**more):
    trip = {"from_city": "Chennai", "to_city": "Bangalore", "date_text": "this Friday"}
    return {**graph.WEB_START_STATE, "trip": trip, "messages": [graph.HumanMessage("AC sleeper Friday night")], **more}


def test_answer_has_the_link_and_claims_no_booking(fake_web):
    r = web.search_web_buses("Chennai", "Bangalore", "this Friday")
    text = graph.answer(state(results=r, pick="W2"))["messages"][0].content
    assert "**Good, 22:00" in text and URL in text and "Nothing is booked or held" in text


def test_an_invented_pick_becomes_the_first_bus(fake_web, monkeypatch):
    class FakeModel:
        def with_structured_output(self, *a, **k): return self
        async def ainvoke(self, messages): return graph.Pick(id="W99")
    monkeypatch.setattr(graph, "llm", FakeModel())
    r = web.search_web_buses("Chennai", "Bangalore", "this Friday")
    assert asyncio.run(graph.choose(state(results=r)))["pick"] == "W1"


def test_missing_city_is_asked_for():
    trip = {"from_city": "Chennai", "to_city": None, "date_text": "tomorrow"}
    update = asyncio.run(graph.web_search({}, state(trip=trip)))
    assert "the city you go to" in update["messages"][0].content
    assert graph.after_search(state()) == graph.END


def test_a_bus_after_midnight_is_marked():
    assert "after midnight" in graph.line(bus("Late", departs="00:05"))
    assert "after midnight" not in graph.line(bus("Evening", departs="22:00"))


async def test_past_date_through_the_server_reads_well():
    from build4_graph_mcp.mcp_tools import open_tools
    async with open_tools(graph.WEB_SERVERS) as tools:
        trip = {"from_city": "Chennai", "to_city": "Madurai", "date_text": "2026-12-01"}
        update = await graph.web_search(tools, state(trip=trip))
    assert update["messages"][0].content == ("I could not search: 2026-12-01 is in the past. "
                                             "Please give me a future date.")
