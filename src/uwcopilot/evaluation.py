"""Evaluation harness. Every number in the README comes from here."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .agent import retrieve_for
from .extract import extract
from .rag import Retriever, ask, cited_ids
from .rules import evaluate
from .schema import FIELD_ORDER, Submission

SCALAR_FIELDS = [f for f in FIELD_ORDER if f != "risk_factors"]


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson interval for a proportion. Honest error bars on small test sets:
    30 out of 30 correct still only shows the true rate is probably above ~0.89."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def environment() -> dict:
    """Which machine produced a result, so Mac mini and Mac Studio runs can be compared."""
    import platform
    import subprocess

    chip = platform.processor() or platform.machine()
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or chip
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout)
        ram = f"{mem // 2**30}GB"
    except Exception:  # not a Mac
        ram = "unknown"
    return {"chip": chip, "ram": ram, "os": platform.platform()}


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
    by_tag: dict[str, list[int]] = {}
    tok_in = tok_out = 0
    for row in rows:
        gold = row["gold"]
        r = extract(row["email"], llm, retry=retry, fewshot=fewshot, postprocess=postprocess)
        lat.append(r.seconds)
        tok_in += r.tokens_in
        tok_out += r.tokens_out
        json_ok += r.json_valid
        pred = r.submission.to_target_dict() if r.submission else (r.data or {})
        right = False
        if r.submission:
            schema_ok += 1
            right = evaluate(r.submission).decision.value == row["decision"]
            decision_ok += right
        for t in row.get("tags", []):
            by_tag.setdefault(t, [0, 0])
            by_tag[t][0] += right
            by_tag[t][1] += 1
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
            failures.append({"gold": gold, "pred": pred, "error": r.error, "raw": r.raw[:1500]})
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
        "decision_accuracy_ci95": wilson(decision_ok, n),
        "all_fields_exact_ci95": wilson(exact, n),
        "decision_accuracy_by_tag": {t: {"accuracy": round(k / m, 3), "n": m, "ci95": wilson(k, m)}
                                     for t, (k, m) in sorted(by_tag.items())},
        "latency_mean_s": round(statistics.mean(lat), 2) if lat else 0,
        "latency_p95_s": round(_p95(lat), 2),
        "tokens_in_per_call": round(tok_in / n) if tok_in else None,
        "tokens_out_per_call": round(tok_out / n) if tok_out else None,
        "cost_usd_per_1k_calls": round(cost_per_call(llm, tok_in / n, tok_out / n) * 1000, 4) if tok_in else None,
        "test_set": Path(gold_path).name,
        "environment": environment(),
        "sample_failures": failures,
    }


def cost_per_call(llm, tokens_in: float, tokens_out: float) -> float:
    """Pay per token cost in USD, from the backend's list prices per million tokens (0 for local models)."""
    pin, pout = getattr(llm, "price_per_mtok", (0.0, 0.0))
    return (tokens_in * pin + tokens_out * pout) / 1_000_000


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
    cited_expected = invalid = false_refusal = ungrounded = bad_numbers = fallback = 0
    lat = []
    for q in qs:
        out = ask(q["question"], retriever, llm, line=q.get("line"))
        cited_expected += q["expected"] in cited_ids(out["model_answer"])  # the model's own citation, not the fallback
        invalid += bool(out["invalid_citations"])
        # every question here IS answered by a guideline clause, so a refusal is false when the clause was retrieved
        false_refusal += out["model_refused"] and q["expected"] in out["retrieved"]
        ungrounded += out["ungrounded"]
        bad_numbers += bool(out["unsupported_numbers"])
        fallback += out["fallback"] is not None
        lat.append(out["seconds"])
    n = len(qs)
    return {
        "model": llm.name, "n": n,
        "cites_expected_clause": round(cited_expected / n, 3),
        "cites_expected_clause_ci95": wilson(cited_expected, n),
        "answers_with_invented_citation": round(invalid / n, 3),
        "false_refusals": round(false_refusal / n, 3),
        "ungrounded_answers": round(ungrounded / n, 3),
        "answers_with_unsupported_numbers": round(bad_numbers / n, 3),
        "extractive_fallbacks_used": round(fallback / n, 3),
        "latency_mean_s": round(statistics.mean(lat), 2),
        "environment": environment(),
    }


def to_markdown(results: list[dict]) -> str:
    """Side by side table for extraction results."""
    keys = ["n", "json_valid", "schema_valid", "all_fields_exact", "risk_factor_f1",
            "decision_accuracy_end_to_end", "decision_accuracy_ci95", "latency_mean_s", "latency_p95_s",
            "cost_usd_per_1k_calls"]
    head = "| metric | " + " | ".join(r.get("label", r["model"]) for r in results) + " |"
    sep = "|---|" + "---|" * len(results)
    rows = [f"| {k} | " + " | ".join(_cell(r.get(k)) for r in results) + " |" for k in keys]
    tags = sorted({t for r in results for t in r.get("decision_accuracy_by_tag", {})})
    rows += [f"| decision accuracy: {t} | " + " | ".join(
        _cell(r.get("decision_accuracy_by_tag", {}).get(t, {}).get("accuracy")) for r in results) + " |" for t in tags]
    return "\n".join([head, sep, *rows])


def _cell(v) -> str:
    if isinstance(v, list) and len(v) == 2:
        return f"{v[0]} to {v[1]}"
    return "" if v is None else str(v)
