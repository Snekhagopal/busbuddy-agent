import pytest

from busbuddy import tools

FRI = "2026-12-11"


def test_search_with_all_filters():
    buses = tools.search_buses("Chennai", "Bangalore", FRI, ac=True, sleeper=True, max_price=1200)
    assert [b["bus_id"] for b in buses] == ["B101", "B102"]
    assert buses[0]["date"] == FRI


def test_search_understands_date_words_and_city_names():
    buses = tools.search_buses("chennai", "Bengaluru", "this Friday", ac=True, sleeper=True)
    assert [b["bus_id"] for b in buses] == ["B101", "B102", "B103"]
    assert buses[0]["date"] == FRI


def test_buses_run_on_any_future_day():
    assert len(tools.search_buses("Chennai", "Bangalore", "25 December")) == 5


def test_wrong_direction_finds_nothing():
    assert tools.search_buses("Bangalore", "Chennai", FRI) == []


def test_past_or_unclear_date_is_an_error():
    with pytest.raises(ValueError, match="past"):
        tools.search_buses("Chennai", "Bangalore", "2026-12-01")
    with pytest.raises(ValueError, match="Ask the user"):
        tools.search_buses("Chennai", "Bangalore", "sometime soon")


def test_reviews_show_the_b102_problem():
    r = tools.get_reviews("B102")
    assert r["count"] == 3 and "AC not working" in r["reviews"]


def test_unknown_bus_is_an_error():
    with pytest.raises(ValueError, match="Unknown bus_id"):
        tools.get_reviews("B999")


def test_hold_then_hold_again_fails():
    first = tools.hold_seat("B101", FRI, "12U")
    assert first["ok"] and first["hold_id"] == "H-7781" and first["price"] == 1150
    assert tools.hold_seat("B101", FRI, "12U") == {"ok": False, "error": "seat_taken"}


def test_hold_is_saved_and_only_for_that_day():
    tools.hold_seat("B101", FRI, "12U")
    friday = tools.get_seat_layout("B101", FRI)["seats"]
    saturday = tools.get_seat_layout("B101", "2026-12-12")["seats"]
    assert {"seat": "12U", "type": "window", "free": False} in friday
    assert {"seat": "12U", "type": "window", "free": True} in saturday


def test_unknown_seat_is_an_error():
    with pytest.raises(ValueError, match="no seat"):
        tools.hold_seat("B101", FRI, "99Z")


def test_payment_link_needs_a_real_hold():
    with pytest.raises(ValueError, match="Unknown hold_id"):
        tools.create_payment_link("H-0000")
    hold = tools.hold_seat("B101", FRI, "12U")
    link = tools.create_payment_link(hold["hold_id"])
    assert link["url"].endswith(hold["hold_id"]) and link["amount"] == 1150


def test_whatsapp_checks_the_phone_and_records_the_message():
    with pytest.raises(ValueError, match="Phone"):
        tools.send_whatsapp("12345", "hi")
    assert tools.send_whatsapp("+919876543210", "hi")["sent"] is True