"""LLM judge: grades what code cannot check, such as "does the reply invent anything?".

A 7B judge is weak. Check its verdicts by hand on a few runs, and keep the code checks
as the main score. If you ever get a bigger model, the judge is the first place to use it.
"""
import json

import ollama
from pydantic import BaseModel, Field

from busbuddy.config import MODEL, NUM_CTX

JUDGE_MODEL = MODEL


class Verdict(BaseModel):
    facts_match: bool = Field(description="Every fact in the reply matches the tool results")
    hold_details: bool = Field(description="If a seat was held: price, seat, hold id and payment link "
                                           "are in the reply. True when no seat was held.")
    short_and_polite: bool
    invents_nothing: bool = Field(description="No bus, price, seat or promise that the tool results do not show")
    reason: str = Field(description="One short sentence")


JUDGE_PROMPT = """You grade the final reply of a bus-booking assistant in India.
You get the user's request, the tool results the assistant saw, the seat that was held (if any),
and the reply. Answer each question with true or false. Be strict: a wrong price or a bus that
is not in the tool results means facts_match and invents_nothing are false."""


def judge(user_text: str, run: dict) -> Verdict:
    evidence = {"tool_results": run["tool_results"][-8:],        # the last results, to fit the context
                "held": run["holds"][0] if run["holds"] else None}
    response = ollama.chat(
        model=JUDGE_MODEL,
        messages=[{"role": "system", "content": JUDGE_PROMPT},
                  {"role": "user", "content": f"Request: {user_text}\n\n"
                                              f"Evidence: {json.dumps(evidence)}\n\n"
                                              f"Reply: {run['reply']}"}],
        format=Verdict.model_json_schema(),
        options={"temperature": 0, "num_ctx": NUM_CTX},
    )
    return Verdict.model_validate_json(response.message.content)


def judge_passed(v: Verdict) -> bool:
    return v.facts_match and v.hold_details and v.short_and_polite and v.invents_nothing