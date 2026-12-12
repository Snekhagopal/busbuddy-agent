"""Live bus search: find route pages on the web and read the buses listed on them.

No LLM in here, and no API key. The steps:
    search (DuckDuckGo and others, through ddgs) -> keep known bus sites -> fetch the pages
    -> read each bus "card" (operator, type, time, fare, rating) -> filter and rank

What the web can NOT tell us: which seat numbers are free, and the exact fare on your
travel day (a route page lists fares for the day the site picks). So a web bus is never
held or paid here. The user gets the link and finishes on the bus site.
"""
import re
import time as clock
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from lxml import html

from busbuddy.tools import CITY_NAMES, _day

# Users pay on the page we link to, so only well-known bus sites are read and linked.
BUS_SITES = ("redbus.in", "makemytrip.com", "abhibus.com", "goibibo.com", "easemytrip.com",
             "zingbus.com", "intrcity.com", "flixbus.in", "freshbus.com", "nuego.in", "paytm.com")
ROUTE_PAGE = "https://www.easemytrip.com/bus/{}-to-{}-bus-tickets/"    # works without a search
USER_AGENT = "Mozilla/5.0 (compatible; BusBuddy/1.0)"
MAX_PAGES = 6
MAX_BYTES = 5_000_000

PRICE = re.compile(r"(?:₹|\bRs\.?|\bINR)\s*(\d[\d,]*)")
TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b(?:\s*([AaPp])\.?[Mm])?")
DURATION = re.compile(r"\b\d{1,2}\s*(?:h|hrs?)\b", re.I)
KIND = re.compile(r"\b(?:sleeper|seater|semi[- ]sleeper)\b", re.I)
NON_AC = re.compile(r"\bnon[- ]?a\.?/?c\b", re.I)
AC = re.compile(r"\ba\.?/?c\b", re.I)
# Where the operator's name ends and the description of the bus begins.
TYPE_START = re.compile(r"\b(?:non[- ]?a/?c|a/?c|volvo|bharat ?benz|scania|mercedes|ashok leyland|tata|"
                        r"eicher|electric|multi[- ]?axle|sleeper|seater|semi[- ]sleeper)\b", re.I)


class WebSearchError(RuntimeError):
    """The web could not be searched or read. Not the same as "no buses found"."""


# ---------- small helpers ----------

def _words(text: str) -> str:
    """Lower case, only words, and one name per city: 'Chennai-to-Bengaluru' -> 'chennai to bangalore'."""
    words = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    for other, name in CITY_NAMES.items():
        words = re.sub(rf"\b{other}\b", name, words)
    return words


def is_route(text: str, from_city: str, to_city: str) -> bool:
    """True if the text names this route in this direction."""
    route = rf"\b{re.escape(_words(from_city))} (?:to )?{re.escape(_words(to_city))}\b"
    return re.search(route, _words(text)) is not None


def allowed_site(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(host == s or host.endswith("." + s) for s in BUS_SITES)


def part_of_day(text: str) -> str | None:
    """'Friday night' -> 'night'. The router does not read this, so code does."""
    m = re.search(r"(night|evening|morning|afternoon)\b", text.lower())
    return m[1] if m else None


def leaves_in(departs: str, part: str | None) -> bool:
    hour = int(departs[:2])
    return {"night": hour >= 19 or hour < 4, "evening": 16 <= hour < 21,
            "morning": 4 <= hour < 12, "afternoon": 12 <= hour < 17}.get(part, True)


# ---------- reading a page ----------

def _clock(m: re.Match) -> str:
    hour, half = int(m[1]), (m[3] or "").lower()
    if half:
        hour = hour % 12 + (12 if half == "p" else 0)
    return f"{hour:02d}:{m[2]}"


def read_card(text: str) -> dict | None:
    """One bus from the text of one card, or None if a needed fact is missing."""
    start = TYPE_START.search(text)
    time = TIME.search(text, start.end()) if start else None
    if not time or not KIND.search(text):
        return None
    # A real card has a departure, an arrival and ONE duration. Without this rule, "the journey
    # takes around 07:04 hours" in a marketing paragraph was read as a bus leaving at 07:04, and
    # an operator's summary ("7h - 8h", several buses) gave the cheapest fare to the wrong bus.
    if len(TIME.findall(text)) < 2 or len(DURATION.findall(text)) != 1:
        return None
    operator = re.split(r"\s\d(?:\.\d)?\s*(?:/|\+)\s*\d", text[:start.start()])[0]   # "FlixBus 4.5/5"
    operator = re.sub(r"\s+AD$", "", operator.strip(" -|,"))                         # AD: a paid listing
    if not 2 < len(operator) <= 50 or PRICE.search(operator) or not re.search(r"[A-Za-z]{3}", operator):
        return None
    # A struck-out old fare comes before "From 625": the fare to pay is the lowest real one.
    # "Save 125" and "100 off" are discounts, not fares.
    prices = [int(m[1].replace(",", "")) for m in PRICE.finditer(text)
              if not re.search(r"(?:save|upto|up to|extra|offer\s*:)\s*$", text[:m.start()], re.I)
              and not re.match(r"\s*off\b", text[m.end():], re.I)]
    prices = [p for p in prices if 100 <= p <= 10_000]
    if not prices:
        return None
    kind = text[start.start():time.start()]
    rating = re.search(r"\b([1-4]\.\d|5\.0)\b(?:\s*/\s*5)?(?:\s+(\d+)\b(?!\s*(?:Single|Seats|Window)))?", text[start.end():])
    return {"operator": operator, "departs": _clock(time),
            "ac": bool(AC.search(NON_AC.sub(" ", kind))),
            "sleeper": bool(re.search(r"(?<!semi)(?<!semi[- ])\bsleeper\b", kind, re.I)),
            "price": min(prices), "rating": float(rating[1]) if rating else None}


def read_page(page: str) -> tuple[str, list[dict]]:
    """The title, and every bus card: the smallest elements with a type, a time and a fare."""
    root = html.document_fromstring(page.encode(), parser=html.HTMLParser(encoding="utf-8"))
    title = root.findtext(".//title") or ""
    for junk in root.xpath("//script|//style|//noscript|//template"):
        junk.drop_tree()
    buses, used = [], set()
    for el in reversed(list(root.iter("div", "li", "tr", "article", "section", "a"))):   # children first
        if el in used:
            continue
        text = re.sub(r"\s+", " ", " ".join(el.itertext())).strip()
        if len(text) > 1500 or not (KIND.search(text) and TIME.search(text) and PRICE.search(text)):
            continue
        bus = read_card(text)
        if bus:
            buses.append(bus)
            used.update(el.iterancestors())              # a parent holds several cards: skip it
    return title, buses[::-1]


# ---------- the web ----------

def _get(client: httpx.Client, url: str) -> str | None:
    """Fetch one page. Every redirect is checked again, so we never leave the known sites."""
    for _ in range(4):
        if not allowed_site(url):
            return None
        with client.stream("GET", url) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["location"])
                continue
            if response.status_code != 200:
                return None
            body = b""
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    return None
            return body.decode("utf-8", errors="replace")
    return None


def _robots_allow(client: httpx.Client, url: str) -> bool:
    """Ask the site's robots.txt first. No robots.txt means yes; a broken site means no."""
    parts = urlsplit(url)
    response = client.get(f"{parts.scheme}://{parts.netloc}/robots.txt", follow_redirects=True)
    if 400 <= response.status_code < 500:
        return response.status_code not in (401, 403)
    if response.status_code != 200:
        return False
    robots = RobotFileParser()
    robots.parse(response.text.splitlines())
    return robots.can_fetch("BusBuddy", url)


def find_pages(from_city: str, to_city: str, extra: str = "") -> tuple[list[str], bool]:
    """(pages about this route on known bus sites, did the web search answer).

    The free search engines limit how often you ask, and then say "no results". So: one
    query at a time, stop when there are enough pages, and always add ROUTE_PAGE, which
    needs no search."""
    urls, answered = [], False
    for query in (f"{from_city} to {to_city} {extra} bus tickets price timings",
                  f"{from_city} to {to_city} bus booking online"):
        try:
            hits = DDGS(timeout=15).text(" ".join(query.split()), region="in-en", max_results=10)
        except DDGSException:
            continue
        answered = True
        for hit in hits:
            url = hit.get("href", "").split("?")[0].split("#")[0]    # ?onward=17-Oct-2024 is an old date
            if allowed_site(url) and url not in urls and is_route(f"{url} {hit.get('title', '')}", from_city, to_city):
                urls.append(url)
        if len(urls) >= 3:
            break
    slug = lambda city: _words(city).replace(" ", "-")
    direct = ROUTE_PAGE.format(slug(from_city), slug(to_city))
    return [direct] + [u for u in urls if u != direct][:MAX_PAGES - 1], answered


def read_buses(url: str, from_city: str, to_city: str) -> list[dict] | None:
    """The buses on one page, or None if the page could not be read."""
    try:
        with httpx.Client(timeout=20, headers={"User-Agent": USER_AGENT}) as client:
            page = _get(client, url) if _robots_allow(client, url) else None
        if not page or len(page) < 500:                              # some sites answer bots with ~nothing
            return None
        title, buses = read_page(page)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, html.etree.ParserError):
        return None
    if not is_route(title, from_city, to_city):                      # wrong route or direction
        return None
    site = next(s for s in BUS_SITES if urlsplit(url).hostname.endswith(s))
    return [{**bus, "site": site, "url": url} for bus in buses]


_cache: dict = {}                # (from, to, extra) -> (when, pages read, buses)
CACHE_SECONDS = 600              # ask the sites again after 10 minutes


def live_buses(from_city: str, to_city: str, extra: str = "") -> tuple[int, list[dict]]:
    """(pages read, every bus found on this route), with one row per operator and time."""
    key = (_words(from_city), _words(to_city), extra)
    if key in _cache and clock.time() - _cache[key][0] < CACHE_SECONDS:
        return _cache[key][1:]
    urls, answered = find_pages(from_city, to_city, extra)
    with ThreadPoolExecutor() as pool:
        pages = [p for p in pool.map(lambda u: read_buses(u, from_city, to_city), urls) if p is not None]
    best = {}
    for bus in (b for page in pages for b in page):
        same = (_words(bus["operator"]), bus["departs"], bus["ac"], bus["sleeper"])
        if same not in best or bus["price"] < best[same]["price"]:   # two sites, one bus: the cheaper
            best[same] = {**bus, "rating": bus["rating"] or best.get(same, {}).get("rating")}
    buses = list(best.values())
    if not buses and (not answered or not pages):    # we could not look: do not say "no buses"
        raise WebSearchError("The web search or the bus sites did not answer. Try again in a few minutes.")
    if buses:
        _cache[key] = (clock.time(), len(pages), buses)
    return len(pages), buses


def search_web_buses(from_city: str, to_city: str, date: str, ac: bool | None = None,
                     sleeper: bool | None = None, max_price: int | None = None,
                     time_of_day: str | None = None, cheapest: bool = False, limit: int = 8) -> dict:
    """Live buses that fit, best first. Each gets an id (W1, W2, ...) that lives for this answer only."""
    if not _words(from_city) or not _words(to_city) or _words(from_city) == _words(to_city):
        raise ValueError("Give two different cities.")
    day = _day(date)
    extra = " ".join(w for w, on in (("AC", ac), ("sleeper", sleeper)) if on)
    pages, buses = live_buses(from_city, to_city, extra)
    fits = [b for b in buses
            if (ac is None or b["ac"] == ac) and (sleeper is None or b["sleeper"] == sleeper)
            and (max_price is None or b["price"] <= max_price) and leaves_in(b["departs"], time_of_day)]
    by_price = lambda b: (b["price"], -(b["rating"] or 0))
    by_rating = lambda b: (-(b["rating"] or 0), b["price"])
    ranked = sorted(fits, key=by_price if cheapest else by_rating)[:limit]
    return {"date": day.isoformat(), "pages_read": pages, "found": len(buses), "fits": len(fits),
            "buses": [{"id": f"W{i}", **b} for i, b in enumerate(ranked, 1)],
            "others": [] if fits else sorted(buses, key=by_price)[:3]}   # nothing fits: show what exists
