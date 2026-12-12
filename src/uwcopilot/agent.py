"""Triage agent: extract -> validate -> rules -> retrieve -> explain -> check.

A deliberately simple, explicit orchestration (no framework) so every step is
visible in the trace. Design choices worth defending in a review:
  * the LLM never makes the binding decision; the rules engine does
  * extraction failures degrade to NEEDS_HUMAN instead of guessing
  * the note's citations are checked against what was actually retrieved
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .extract import extract
from .prompts import NOTE_SYSTEM
from .rag import Retriever, cited_ids
from .rules import evaluate
from .schema import Submission

FACTOR_QUERY = {
    "no_mfa": "no multi-factor authentication on remote access",
    "prior_ransomware": "previous ransomware attack",
    "unpatched_systems": "unpatched end of life systems",
    "large_pii_volume": "large volume of personal data records",
    "flood_zone": "location in a flood zone",
    "vacant_premises": "vacant unoccupied buildings",
    "unsprinklered": "no sprinkler protection",
    "timber_frame": "timber frame construction",
    "red_sea_transit": "voyages through the Red Sea",
    "sanctioned_destination": "shipments to sanctioned destinations",
    "high_value_electronics": "high value electronics cargo",
    "temperature_sensitive": "temperature sensitive cargo reefer",
    "us_exposure": "fee income from US clients",
    "prior_regulatory_action": "previous regulatory investigation or fine",
    "no_quality_management": "no quality management system",
}


@dataclass
class TriageResult:
    status: str  # OK or NEEDS_HUMAN
    decision: str | None = None
    submission: dict | None = None
    triggered: list[dict] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    note: str | None = None
    citation_check: dict | None = None
    trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def retrieval_queries(s: Submission) -> list[str]:
    lob = s.line_of_business.replace("_", " ")
    qs = [f"{lob} delegated authority limit"]
    if s.claims_last_5y:
        qs.append("number of claims in last five years and total losses")
    qs += [FACTOR_QUERY[f] for f in s.risk_factors]
    if s.line_of_business == "professional_indemnity":
        qs.append("large firms fee income threshold")
    return qs


def retrieve_for(s: Submission, retriever: Retriever, k_per_query: int = 2) -> list[str]:
    seen: list[str] = []
    for q in retrieval_queries(s):
        for chunk, _ in retriever.search(q, k=k_per_query, line=s.line_of_business):
            if chunk.clause_id not in seen:
                seen.append(chunk.clause_id)
    return seen


def triage(email: str, extractor, retriever: Retriever, writer=None) -> TriageResult:
    res = TriageResult(status="OK")

    t0 = time.perf_counter()
    ex = extract(email, extractor)
    res.trace.append({"step": "extract", "model": extractor.name, "attempts": ex.attempts,
                      "ok": ex.submission is not None, "seconds": round(ex.seconds, 2), "error": ex.error})
    if ex.submission is None:
        res.status = "NEEDS_HUMAN"
        return res
    s = ex.submission
    res.submission = s.to_target_dict()

    outcome = evaluate(s)
    res.decision = outcome.decision.value
    res.triggered = [t.model_dump(mode="json") for t in outcome.triggered]
    res.trace.append({"step": "rules", "decision": res.decision, "triggered": [t.clause_id for t in outcome.triggered]})

    res.retrieved = retrieve_for(s, retriever)
    res.trace.append({"step": "retrieve", "clauses": res.retrieved})

    by_id = {c.clause_id: c for c in retriever.chunks}
    context = "\n".join(by_id[i].rendered for i in res.retrieved)
    reasons = "\n".join(f"- {t.clause_id}: {t.message}" for t in outcome.triggered) or "- none"
    if writer is not None:
        gen = writer.chat([
            {"role": "system", "content": NOTE_SYSTEM},
            {"role": "user", "content": (
                f"Decision: {res.decision}\nInsured: {s.insured_name} ({s.line_of_business}, {s.territory})\n"
                f"Rules triggered:\n{reasons}\n\nGuideline clauses:\n{context}")},
        ], max_tokens=220)
        res.note = gen.text.strip()
        res.trace.append({"step": "write_note", "model": writer.name, "seconds": round(gen.seconds, 2)})
    else:  # template fallback: still grounded, no LLM needed
        res.note = f"{res.decision}: " + "; ".join(f"{t.message} [{t.clause_id}]" for t in outcome.triggered) if outcome.triggered else "ACCEPT: no guideline triggers."

    cites = cited_ids(res.note or "")
    trig = {t.clause_id for t in outcome.triggered}
    res.citation_check = {
        "cited": cites,
        "invalid": [c for c in cites if c not in res.retrieved],
        "triggered_not_cited": sorted(trig - set(cites)),
        "triggered_not_retrieved": sorted(trig - set(res.retrieved)),
    }
    res.trace.append({"step": "total", "seconds": round(time.perf_counter() - t0, 2)})
    return res
