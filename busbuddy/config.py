import os
from datetime import date

MODEL = "qwen2.5:7b"      # the local model Ollama runs; use "qwen2.5:3b" if 7b is too slow
NUM_CTX = 4096            # how many tokens the model can see at once (prompt + tools + chat)
USER_PHONE = "+919876543210"

# Stage 10: the observer and the budget guard (busbuddy/trace.py)
MAX_TOKENS_PER_RUN = 60_000   # a run that reads + writes more tokens than this is stopped
PRICE_PER_MILLION = 0.0       # dollars per million tokens: 0 for a local model; fill in a hosted price


def today() -> date:
    """The real date from the clock, unless BUSBUDDY_TODAY freezes it (tests and demos)."""
    fixed = os.environ.get("BUSBUDDY_TODAY")          # e.g. "2026-12-06"
    return date.fromisoformat(fixed) if fixed else date.today()


def today_text() -> str:
    """Today's date for prompts, e.g. 'Sunday 2026-12-06'."""
    d = today()
    return f"{d:%A} {d.isoformat()}"