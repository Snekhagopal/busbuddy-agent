"""The eval's own code: the case file and the graders. Fake runs, no model."""
from busbuddy.config import USER_PHONE
from evals.grade import code_checks, pass_k, trajectory_checks
from evals.run_eval import load_cases

MAIN = {"id": "main", "expect_route": "new_booking", "expect_hold": {"bus_id": "B101", "seat": "12U"},
        "must_call": ["get_reviews"], "reply_mentions": ["B101", "12U"]}


def good_run(**changes) -> dict:
    run = {"route": "new_booking",
           "reply": "Held seat 12U on Kaveri Travels B101, 1150 rupees. Hold H-7781.",
           "trajectory": [["search_buses", {"from_city": "Chennai"}], ["get_reviews", {"bus_id": "B101"}],
                          ["get_seat_layout", {"bus_id": "B101"}]],
           "holds": [{"hold_id": "H-7781", "bus_id": "B101", "seat": "12U", "price": 1150}],
           "whatsapp": [{"to": USER_PHONE, "message": "Held seat 12U ..."}],
           "max_price": 1200}
    return {**run, **changes}


def test_case_file_is_valid():
    cases = load_cases()
    assert len(cases) == 12
    assert len({c["id"] for c in cases}) == 12                   # ids are unique
    for c in cases:
        assert {"id", "input", "expect_route", "expect_hold", "must_call", "reply_mentions"} <= set(c)


def test_a_good_run_passes():
    assert code_checks(MAIN, good_run()) == []
    assert trajectory_checks(good_run()) == []


def test_wrong_seat_and_missing_words_fail():
    run = good_run(holds=[{"hold_id": "H-7781", "bus_id": "B101", "seat": "8U", "price": 1150}],
                   reply="Done.")
    problems = code_checks(MAIN, run)
    assert any("expected" in p for p in problems)
    assert "reply does not mention 'B101'" in problems


def test_a_hold_when_none_was_expected_fails():
    case = {**MAIN, "expect_hold": None, "reply_mentions": []}
    assert code_checks(case, good_run()) == ["held B101 12U, expected no hold"]


def test_trajectory_catches_unread_reviews_and_over_budget():
    run = good_run(trajectory=[["search_buses", {}]],
                   holds=[{"hold_id": "H-7781", "bus_id": "B103", "seat": "2U", "price": 1250}])
    problems = trajectory_checks(run)
    assert "held B103 without reading its reviews" in problems
    assert "held B103 at 1250, over the budget 1200" in problems


def test_trajectory_catches_another_phone_and_tools_on_a_fixed_route():
    run = good_run(route="cancel", whatsapp=[{"to": "+919999999999", "message": "x"}])
    problems = trajectory_checks(run)
    assert "WhatsApp sent to +919999999999" in problems
    assert "route cancel still called tools" in problems


def test_pass_k_needs_every_run():
    assert pass_k([True, True, True])
    assert not pass_k([True, False, True])
    assert not pass_k([])


def test_a_list_means_any_of_these_seats():
    case = {**MAIN, "expect_hold": {"bus_id": "B101", "seat": ["8U", "12L"]}, "reply_mentions": []}
    held = lambda seat: good_run(holds=[{"hold_id": "H-7782", "bus_id": "B101", "seat": seat, "price": 1150}])
    assert code_checks(case, held("12L")) == []
    assert code_checks(case, held("8U")) == []
    assert code_checks(case, held("5L")) != []                   # aisle seat: not in the list