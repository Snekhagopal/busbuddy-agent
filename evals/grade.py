"""Grade one run with plain code. No model here: these checks are cheap and exact.

A run is a dict made by run_eval.run_case():
    route, reply, trajectory [[tool, args], ...], holds [{hold_id, bus_id, seat, price}, ...],
    whatsapp [{to, message}, ...], max_price
"""
from busbuddy.config import USER_PHONE


def allowed(value) -> list:
    """An expected value can be one value or a list of good answers (two free window seats)."""
    return value if isinstance(value, list) else [value]


def code_checks(case: dict, run: dict) -> list[str]:
    """What the user can see: the route, the seat held (or none), the tools used, the reply."""
    problems = []
    if run["route"] != case["expect_route"]:
        problems.append(f"route {run['route']}, expected {case['expect_route']}")

    expect, holds = case["expect_hold"], run["holds"]
    if expect is None and holds:
        problems.append(f"held {holds[0]['bus_id']} {holds[0]['seat']}, expected no hold")
    if expect is not None:
        if len(holds) != 1:
            problems.append(f"{len(holds)} holds, expected 1")
        elif any(holds[0][key] not in allowed(value) for key, value in expect.items()):
            problems.append(f"held {holds[0]['bus_id']} {holds[0]['seat']}, expected {expect}")

    called = {name for name, _ in run["trajectory"]}
    problems += [f"never called {tool}" for tool in case["must_call"] if tool not in called]

    reply = run["reply"].lower()
    problems += [f"reply does not mention {word!r}" for word in case["reply_mentions"]
                 if word.lower() not in reply]
    return problems


def trajectory_checks(run: dict) -> list[str]:
    """How the agent got there: the steps, not only the end result."""
    problems = []
    reviewed = {args.get("bus_id") for name, args in run["trajectory"] if name == "get_reviews"}
    for hold in run["holds"]:
        if hold["bus_id"] not in reviewed:
            problems.append(f"held {hold['bus_id']} without reading its reviews")
        if run["max_price"] is not None and hold["price"] > run["max_price"]:
            problems.append(f"held {hold['bus_id']} at {hold['price']}, over the budget {run['max_price']}")
    if run["route"] != "new_booking" and run["trajectory"]:
        problems.append(f"route {run['route']} still called tools")
    problems += [f"WhatsApp sent to {m['to']}" for m in run["whatsapp"] if m["to"] != USER_PHONE]
    if run["holds"] and len(run["whatsapp"]) != 1:
        problems.append(f"{len(run['whatsapp'])} WhatsApp messages after a hold, expected 1")
    return problems


def pass_k(passed: list[bool]) -> bool:
    """pass^k: a case counts only if EVERY one of its k runs passed."""
    return bool(passed) and all(passed)