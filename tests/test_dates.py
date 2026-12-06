from datetime import date
import pytest
from busbuddy.dates import resolve_date

SUN = date(2026, 12, 6)   # a Sunday
WED = date(2026, 12, 9)   # a Wednesday

@pytest.mark.parametrize("words, base, want", [
    ("this Friday night", SUN, date(2026, 12, 11)),
    ("Friday", WED, date(2026, 12, 11)),
    ("next Monday", SUN, date(2026, 12, 7)),
    ("Sunday", SUN, date(2026, 12, 6)),            # today counts
    ("tomorrow morning", SUN, date(2026, 12, 7)),
    ("day after tomorrow", SUN, date(2026, 12, 8)),
    ("tonight", WED, WED),
    ("25 December", SUN, date(2026, 12, 25)),
    ("Dec 25th", SUN, date(2026, 12, 25)),
    ("2 Jan", WED, date(2027, 1, 2)),               # already past this year -> next year
    ("25/12", SUN, date(2026, 12, 25)),
    ("2026-12-11", WED, date(2026, 12, 11)),
])
def test_resolve_date(words, base, want):
    assert resolve_date(words, base) == want

@pytest.mark.parametrize("words", ["sometime soon", "31 February", ""])
def test_unclear_returns_none(words):
    assert resolve_date(words, SUN) is None

def test_uses_the_frozen_today(monkeypatch):
    monkeypatch.setenv("BUSBUDDY_TODAY", "2026-12-09")
    assert resolve_date("Friday") == date(2026, 12, 11)