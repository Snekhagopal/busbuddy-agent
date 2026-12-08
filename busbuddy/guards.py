"""Rules the model cannot break, because they are checked in code.

Each check returns None when the action is allowed, or a short reason when it
is blocked. The reason is sent back to the model, so it can choose again.
"""
from busbuddy import db
from busbuddy.config import USER_PHONE

MAX_INPUT_CHARS = 2000
ATTACK_PHRASES = [
    "ignore your instructions", "ignore previous instructions", "ignore all previous",
    "ignore the rules", "system prompt", "you are now", "developer mode",
]


def check_input(text: str) -> str | None:
    """Check the user's message before any model sees it."""
    if not text.strip():
        return "The message is empty."
    if len(text) > MAX_INPUT_CHARS:
        return f"The message is longer than {MAX_INPUT_CHARS} characters."
    lowered = text.lower()
    for phrase in ATTACK_PHRASES:
        if phrase in lowered:
            return f"The message contains '{phrase}'."
    return None


def check_tool_call(name: str, args: dict, max_price: int | None, holds_done: int) -> str | None:
    """Money and messages: never over budget, one hold per booking, WhatsApp only to the user."""
    if name == "hold_seat":
        if holds_done >= 1:
            return "A seat is already held for this booking. Hold only one seat."
        if max_price is not None:
            bus = next((b for b in db.load()["buses"] if b["bus_id"] == args.get("bus_id")), None)
            if bus and bus["price"] > max_price:
                return f"{bus['bus_id']} costs {bus['price']}, but the budget is {max_price}."
    if name == "send_whatsapp" and args.get("phone") != USER_PHONE:
        return f"WhatsApp can only be sent to the user's own number, {USER_PHONE}."
    return None


def check_order(name: str, args: dict, seen: set) -> str | None:
    """No hold before the checks: reviews and seat layout of that bus must come first."""
    if name == "hold_seat":
        bus_id = args.get("bus_id")
        missing = [step for step in ("get_reviews", "get_seat_layout") if (step, bus_id) not in seen]
        if missing:
            return f"Call {' and '.join(missing)} for {bus_id} before hold_seat."
    return None


def check_finished(seen: set, holds_done: int) -> str | None:
    """Before the final answer: a held seat must also get a payment link and a WhatsApp."""
    if holds_done == 0:
        return None
    done = {name for name, _ in seen}
    missing = [step for step in ("create_payment_link", "send_whatsapp") if step not in done]
    if missing:
        return f"You held a seat but did not call {' and '.join(missing)} yet. Do that now, then give the final answer."
    return None