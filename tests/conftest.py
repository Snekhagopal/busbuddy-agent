"""Shared test setup. pytest runs this before every test automatically."""
import pytest

from busbuddy import db


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    """Every test gets its own clean copy of the data and the same 'today'."""
    monkeypatch.setenv("BUSBUDDY_DB", str(tmp_path / "db.json"))
    monkeypatch.setenv("BUSBUDDY_TODAY", "2026-12-06")     # a Sunday; Friday is 2026-12-11
    db.reset()