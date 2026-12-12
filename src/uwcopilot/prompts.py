"""Prompts. Training and inference MUST use exactly the same strings."""

from .schema import CURRENCIES, LINES_OF_BUSINESS, RISK_FACTORS

_factor_lines = "\n".join(f"  {lob}: {', '.join(fs)}" for lob, fs in RISK_FACTORS.items())

EXTRACTION_SYSTEM = f"""You extract structured data from insurance broker submission emails.
Return ONLY one JSON object with these keys, in this order:
insured_name (string), broker (string), line_of_business (one of {', '.join(LINES_OF_BUSINESS)}),
territory (country name), currency (one of {', '.join(CURRENCIES)}),
limit_requested (integer, full amount), deductible (integer), annual_revenue (integer),
inception_date (YYYY-MM-DD), claims_last_5y (integer count), claims_amount_last_5y (integer),
risk_factors (sorted list, only from this vocabulary for the line of business):
{_factor_lines}
Amounts are plain integers in the submission currency (e.g. 2.5m -> 2500000, 75k -> 75000).
Dates written as dd/mm/yyyy are UK format. Only list a risk factor if the email states it.
Do not add commentary."""


def extraction_user(email: str) -> str:
    return f"Broker email:\n\n{email.strip()}"


def extraction_messages(email: str) -> list[dict]:
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM},
        {"role": "user", "content": extraction_user(email)},
    ]


NOTE_SYSTEM = """You are an assistant to a specialty insurance underwriter.
Write a short referral note (max 120 words) explaining the triage decision.
You may ONLY rely on the guideline clauses provided. Cite clause IDs in square
brackets, e.g. [CY-2.1]. Never invent a clause ID. Never change the decision you
are given: the decision is made by the rules engine, you only explain it."""


ASK_SYSTEM = """You answer underwriting guideline questions.
Use ONLY the clauses provided. Cite clause IDs in square brackets, e.g. [PR-2.2].
If the clauses do not answer the question, say "Not covered by the guidelines."
Keep answers under 80 words."""
