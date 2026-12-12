"""Deterministic rules engine.

The binding triage decision is made here, not by the LLM. Each rule maps to a
clause in data/guidelines, so every decision is explainable and auditable.
The LLM's job is extraction (fine-tuned) and explanation (RAG grounded).
"""

from __future__ import annotations

from .schema import Decision, RuleOutcome, Submission, TriggeredRule

# GEN-1.1 Illustrative fixed rates for authority checks.
FX_TO_GBP = {"GBP": 1.0, "USD": 0.79, "EUR": 0.85}

# xx-1.1 Delegated authority per line, in GBP.
AUTHORITY_GBP = {
    "cyber": ("CY-1.1", 10_000_000),
    "property": ("PR-1.1", 25_000_000),
    "marine_cargo": ("MC-1.1", 15_000_000),
    "professional_indemnity": ("PI-1.1", 10_000_000),
}

# Factor driven rules: factor -> (clause, effect)
FACTOR_RULES = {
    "no_mfa": ("CY-2.1", Decision.DECLINE),
    "prior_ransomware": ("CY-2.2", Decision.REFER),
    "unpatched_systems": ("CY-2.3", Decision.REFER),
    "large_pii_volume": ("CY-2.4", Decision.ACCEPT),  # loading only
    "flood_zone": ("PR-2.1", Decision.REFER),
    "vacant_premises": ("PR-2.2", Decision.DECLINE),
    "timber_frame": ("PR-2.4", Decision.ACCEPT),  # loading only
    "red_sea_transit": ("MC-2.1", Decision.REFER),
    "sanctioned_destination": ("MC-2.2", Decision.DECLINE),
    "temperature_sensitive": ("MC-2.4", Decision.ACCEPT),  # subjectivity only
    "us_exposure": ("PI-2.1", Decision.REFER),
    "prior_regulatory_action": ("PI-2.2", Decision.REFER),
    "no_quality_management": ("PI-2.4", Decision.ACCEPT),  # loading only
}

_RANK = {Decision.ACCEPT: 0, Decision.REFER: 1, Decision.DECLINE: 2}


def evaluate(s: Submission) -> RuleOutcome:
    fx = FX_TO_GBP[s.currency]
    limit_gbp = int(s.limit_requested * fx)
    claims_gbp = int(s.claims_amount_last_5y * fx)
    revenue_gbp = int(s.annual_revenue * fx)
    t: list[TriggeredRule] = []

    clause, authority = AUTHORITY_GBP[s.line_of_business]
    if limit_gbp > authority:
        t.append(TriggeredRule(clause_id=clause, effect=Decision.REFER,
                               message=f"Limit GBP {limit_gbp:,} exceeds delegated authority GBP {authority:,}"))
    if s.claims_last_5y >= 3:
        t.append(TriggeredRule(clause_id="GEN-1.2", effect=Decision.REFER,
                               message=f"{s.claims_last_5y} claims in 5 years (threshold 3)"))
    if claims_gbp > 1_000_000:
        t.append(TriggeredRule(clause_id="GEN-1.3", effect=Decision.REFER,
                               message=f"5 year losses GBP {claims_gbp:,} exceed GBP 1,000,000"))

    for f in s.risk_factors:
        if f not in FACTOR_RULES:  # handled by the threshold rules below
            continue
        clause, effect = FACTOR_RULES[f]
        t.append(TriggeredRule(clause_id=clause, effect=effect, message=f"Risk factor: {f}"))

    if s.line_of_business == "property" and "unsprinklered" in s.risk_factors:
        eff = Decision.REFER if limit_gbp > 5_000_000 else Decision.ACCEPT
        t.append(TriggeredRule(clause_id="PR-2.3", effect=eff,
                               message="Unsprinklered" + (" and sum insured above GBP 5m" if eff == Decision.REFER else ", within GBP 5m")))
    if s.line_of_business == "marine_cargo" and "high_value_electronics" in s.risk_factors:
        eff = Decision.REFER if limit_gbp > 5_000_000 else Decision.ACCEPT
        t.append(TriggeredRule(clause_id="MC-2.3", effect=eff,
                               message="High value electronics" + (" with limit above GBP 5m" if eff == Decision.REFER else ", within GBP 5m")))
    if s.line_of_business == "professional_indemnity" and revenue_gbp > 100_000_000:
        t.append(TriggeredRule(clause_id="PI-2.3", effect=Decision.REFER,
                               message=f"Fee income GBP {revenue_gbp:,} above GBP 100m"))

    decision = max((r.effect for r in t), key=_RANK.get, default=Decision.ACCEPT)
    return RuleOutcome(decision=decision, triggered=t, limit_gbp=limit_gbp)
