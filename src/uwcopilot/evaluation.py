"""Evaluation harness. Every number in the README comes from here."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .agent import retrieve_for
from .extract import extract
from .rag import Retriever, ask
from .rules import evaluate
from .schema import FIELD_ORDER, Submission

SCALAR_FIELDS = [f for f in FIELD_ORDER if f != "risk_factors"]


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def _p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else 0.0


def eval_extraction(gold_path: Path, llm, limit: int | None = None, retry: bool = False,
                    fewshot: int = 0, postprocess: bool = False) -> dict:
    rows = load_jsonl(gold_path, limit)
    n = len(rows)
    json_ok = schema_ok = exact = decision_ok = 0
    field_hits = {f: 0 for f in SCALAR_FIELDS}
    tp = fp = fn = 0
    lat: list[float] = []
    failures = []
    for row in rows:
        gold = row["gold"]
        r = extract(row["email"], llm, retry=retry, fewshot=fewshot, postprocess=postprocess)
        lat.append(r.seconds)
        json_ok += r.json_valid
        pred = r.submission.to_target_dict() if r.submission else (r.data or {})
        if r.submission:
            schema_ok += 1
            decision_ok += evaluate(r.submission).decision.value == row["decision"]
        row_exact = True
        for f in SCALAR_FIELDS:
            hit = str(pred.get(f)).strip().lower() == str(gold[f]).strip().lower()
            field_hits[f] += hit
            row_exact &= hit
        pf = set(pred.get("risk_factors") or []) if isinstance(pred.get("risk_factors"), list) else set()
        gf = set(gold["risk_factors"])
        tp += len(pf & gf); fp += len(pf - gf); fn += len(gf - pf)
        row_exact &= pf == gf
        exact += row_exact
        if not row_exact and len(failures) < 5:
            failures.append({"gold": gold, "pred": pred, "error": r.error})
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "model": llm.name + (f" fewshot={fewshot}" if fewshot else "") + (" +postprocess" if postprocess else ""),
        "n": n,
        "json_valid": round(json_ok / n, 3),
        "schema_valid": round(schema_ok / n, 3),
        "all_fields_exact": round(exact / n, 3),
        "field_accuracy": {f: round(v / n, 3) for f, v in field_hits.items()},
        "risk_factor_precision": round(prec, 3),
        "risk_factor_recall": round(rec, 3),
        "risk_factor_f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
        "decision_accuracy_end_to_end": round(decision_ok / n, 3),
        "latency_mean_s": round(statistics.mean(lat), 2) if lat else 0,
        "latency_p95_s": round(_p95(lat), 2),
        "sample_failures": failures,
    }


def eval_retrieval(questions_path: Path, gold_path: Path, retriever: Retriever) -> dict:
    qs = load_jsonl(questions_path)
    r1 = r3 = 0
    rr = []
    for q in qs:
        ids = [c.clause_id for c, _ in retriever.search(q["question"], k=5, line=q.get("line"))]
        exp = q["expected"]
        r1 += exp in ids[:1]
        r3 += exp in ids[:3]
        rr.append(1 / (ids.index(exp) + 1) if exp in ids else 0.0)
    # Agent retrieval: do retrieved clauses cover every clause the rules engine triggered?
    covered = total = 0
    for row in load_jsonl(gold_path):
        s = Submission.model_validate(row["gold"])
        got = set(retrieve_for(s, retriever))
        trig = {t.clause_id for t in evaluate(s).triggered}
        covered += len(trig & got)
        total += len(trig)
    return {
        "embedder": retriever.embedder.name,
        "questions": len(qs),
        "recall_at_1": round(r1 / len(qs), 3),
        "recall_at_3": round(r3 / len(qs), 3),
        "mrr_at_5": round(statistics.mean(rr), 3),
        "agent_triggered_clause_recall": round(covered / total, 3) if total else 1.0,
    }


def eval_answers(questions_path: Path, retriever: Retriever, llm, limit: int | None = None) -> dict:
    qs = load_jsonl(questions_path, limit)
    cited_expected = invalid = 0
    lat = []
    for q in qs:
        out = ask(q["question"], retriever, llm, line=q.get("line"))
        cited_expected += q["expected"] in out["citations"]
        invalid += bool(out["invalid_citations"])
        lat.append(out["seconds"])
    n = len(qs)
    return {
        "model": llm.name, "n": n,
        "cites_expected_clause": round(cited_expected / n, 3),
        "answers_with_invented_citation": round(invalid / n, 3),
        "latency_mean_s": round(statistics.mean(lat), 2),
    }


def to_markdown(results: list[dict]) -> str:
    """Side by side table for extraction results."""
    keys = ["json_valid", "schema_valid", "all_fields_exact", "risk_factor_f1",
            "decision_accuracy_end_to_end", "latency_mean_s", "latency_p95_s"]
    head = "| metric | " + " | ".join(r["model"] for r in results) + " |"
    sep = "|---|" + "---|" * len(results)
    rows = [f"| {k} | " + " | ".join(str(r.get(k)) for r in results) + " |" for k in keys]
    return "\n".join([head, sep, *rows])
