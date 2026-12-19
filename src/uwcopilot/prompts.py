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


def fewshot_pairs(k: int) -> list[dict]:
    """k worked examples (user email -> assistant JSON) for few-shot prompting.

    Drawn from a separate seed (424242), so they never overlap the train/valid/test
    sets. Chosen to show ISO dates and several risk factors.
    """
    import json

    from .synth import generate

    pool = generate(60, seed=424242)
    pool.sort(key=lambda e: -len(e.submission.risk_factors))  # most informative first
    seen, picked = set(), []
    for e in pool:  # one example per line of business where possible
        if e.submission.line_of_business not in seen or len(seen) == 4:
            picked.append(e)
            seen.add(e.submission.line_of_business)
        if len(picked) == k:
            break
    out = []
    for e in picked:
        out.append({"role": "user", "content": extraction_user(e.email)})
        out.append({"role": "assistant", "content": json.dumps(e.submission.to_target_dict(), separators=(", ", ": "))})
    return out


def extraction_messages(email: str, fewshot: int = 0) -> list[dict]:
    return (
        [{"role": "system", "content": EXTRACTION_SYSTEM}]
        + (fewshot_pairs(fewshot) if fewshot else [])
        + [{"role": "user", "content": extraction_user(email)}]
    )


NOTE_SYSTEM = """You are an assistant to a specialty insurance underwriter.
Write a short referral note (max 120 words) explaining the triage decision.
You may ONLY rely on the guideline clauses provided. Cite clause IDs in square
brackets, e.g. [CY-2.1]. Never invent a clause ID. Never change the decision you
are given: the decision is made by the rules engine, you only explain it."""


ASK_SYSTEM = """You answer underwriting guideline questions.
Use ONLY the clauses provided. Cite clause IDs in square brackets, e.g. [PR-2.2].
Copy amounts exactly as the clause states them.
If any clause applies to the question, answer from it, even if it only partly answers.
Reply "Not covered by the guidelines." only when none of the clauses apply.
Keep answers under 80 words."""
