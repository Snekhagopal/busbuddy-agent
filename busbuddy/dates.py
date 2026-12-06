"""Turn the user's words for a day ("this Friday", "tomorrow", "25 Dec") into a real date.

The model is bad at date maths, so it passes the words and this code does the maths.
"""
import re
from datetime import date, timedelta

from busbuddy.config import today

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def resolve_date(text: str, base: date | None = None) -> date | None:
    """Return the date the words mean, or None if they are unclear."""
    base = base or today()
    t = text.lower().strip()

    # 1. Already exact: 2026-12-11
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))

    # 2. Relative words
    if "day after tomorrow" in t:
        return base + timedelta(days=2)
    if "tomorrow" in t:
        return base + timedelta(days=1)
    if "today" in t or "tonight" in t:
        return base

    # 3. A weekday: "Friday", "this Friday", "next Friday" -> the coming one (today counts)
    for i, name in enumerate(WEEKDAYS):
        if name in t or re.search(rf"\b{name[:3]}\b", t):
            return base + timedelta(days=(i - base.weekday()) % 7)

    # 4. Day and month: "25 December", "Dec 25", "25/12". No year -> the next time it comes.
    day = month = None
    m = re.search(r"\b(\d{1,2})\s*(?:st|nd|rd|th)?\s+([a-z]{3})", t) or re.search(r"\b([a-z]{3})[a-z]*\s+(\d{1,2})(?:st|nd|rd|th)?\b", t)
    if m:
        a, b = m[1], m[2]
        num, word = (a, b) if a.isdigit() else (b, a)
        if word[:3] in MONTHS:
            day, month = int(num), MONTHS.index(word[:3]) + 1
    m2 = re.search(r"\b(\d{1,2})/(\d{1,2})\b", t)
    if month is None and m2:
        day, month = int(m2[1]), int(m2[2])          # Indian order: day/month
    if month:
        try:
            d = date(base.year, month, day)
            return d if d >= base else date(base.year + 1, month, day)
        except ValueError:
            return None                                # e.g. 31 February

    return None