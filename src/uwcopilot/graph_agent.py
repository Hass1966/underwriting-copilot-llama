"""The same triage agent, built as a LangGraph state machine.

Compare with agent.py (plain Python). Same steps, same functions, but here the
control flow is a graph:

    START -> extract --ok--> decide -> retrieve -> write_note -> check -> END
                |  \\--failed, attempts < 2--> repair --> extract   (self-repair loop)
                \\----failed twice----------> human -> END         (NEEDS_HUMAN)

What LangGraph buys: explicit state, visible branching and loops, a drawable
graph, checkpointing (pause/resume, human-in-the-loop) and streaming of each
node's output. What it costs: a dependency and more concepts for five steps.

Run:  uwc triage samples/email_1.txt --graph
Draw: uwc graph   (prints a Mermaid diagram of the compiled graph)
"""

from __future__ import annotations

import time
from typing import Any, TypedDict

from pydantic import ValidationError

from .agent import TriageResult, retrieve_for
from .extract import parse_json_object
from .prompts import NOTE_SYSTEM, extraction_messages
from .rag import Retriever, cited_ids
from .rules import evaluate
from .schema import Submission

MAX_ATTEMPTS = 2


class TriageState(TypedDict, total=False):
    """Everything the nodes share. Each node returns only the keys it changes."""

    email: str
    messages: list[dict]          # extraction conversation (grows on repair)
    attempts: int
    raw: str
    error: str | None
    submission: dict | None
    decision: str | None
    triggered: list[dict]
    retrieved: list[str]
    note: str | None
    citation_check: dict | None
    status: str
    trace: list[dict]


def build_graph(extractor, retriever: Retriever, writer=None, checkpointer=None):
    from langgraph.graph import END, START, StateGraph

    def _log(state: TriageState, entry: dict) -> list[dict]:
        return state.get("trace", []) + [entry]

    # ---------------------------------------------------------------- nodes
    def extract(state: TriageState) -> dict:
        msgs = state.get("messages") or extraction_messages(state["email"])
        gen = extractor.chat(msgs, max_tokens=400)
        attempts = state.get("attempts", 0) + 1
        try:
            sub = Submission.model_validate(parse_json_object(gen.text))
            return {"messages": msgs, "attempts": attempts, "raw": gen.text, "error": None,
                    "submission": sub.to_target_dict(),
                    "trace": _log(state, {"node": "extract", "attempt": attempts, "ok": True, "seconds": round(gen.seconds, 2)})}
        except (ValueError, ValidationError) as e:
            err = str(e)[:800]
            return {"messages": msgs, "attempts": attempts, "raw": gen.text, "error": err, "submission": None,
                    "trace": _log(state, {"node": "extract", "attempt": attempts, "ok": False, "error": err[:200]})}

    def repair(state: TriageState) -> dict:
        msgs = state["messages"] + [
            {"role": "assistant", "content": state["raw"]},
            {"role": "user", "content": f"That output failed validation:\n{state['error']}\nReturn the corrected JSON object only."},
        ]
        return {"messages": msgs, "trace": _log(state, {"node": "repair"})}

    def human(state: TriageState) -> dict:
        return {"status": "NEEDS_HUMAN", "trace": _log(state, {"node": "human", "reason": "extraction failed validation twice"})}

    def decide(state: TriageState) -> dict:
        outcome = evaluate(Submission.model_validate(state["submission"]))
        return {"status": "OK", "decision": outcome.decision.value,
                "triggered": [t.model_dump(mode="json") for t in outcome.triggered],
                "trace": _log(state, {"node": "decide", "decision": outcome.decision.value})}

    def retrieve(state: TriageState) -> dict:
        ids = retrieve_for(Submission.model_validate(state["submission"]), retriever)
        return {"retrieved": ids, "trace": _log(state, {"node": "retrieve", "clauses": ids})}

    def write_note(state: TriageState) -> dict:
        reasons = "\n".join(f"- {t['clause_id']}: {t['message']}" for t in state["triggered"]) or "- none"
        if writer is None:
            note = (f"{state['decision']}: " + "; ".join(f"{t['message']} [{t['clause_id']}]" for t in state["triggered"])
                    if state["triggered"] else "ACCEPT: no guideline triggers.")
            return {"note": note, "trace": _log(state, {"node": "write_note", "model": "template"})}
        by_id = {c.clause_id: c for c in retriever.chunks}
        s = state["submission"]
        gen = writer.chat([
            {"role": "system", "content": NOTE_SYSTEM},
            {"role": "user", "content": (
                f"Decision: {state['decision']}\nInsured: {s['insured_name']} ({s['line_of_business']}, {s['territory']})\n"
                f"Rules triggered:\n{reasons}\n\nGuideline clauses:\n" + "\n".join(by_id[i].rendered for i in state["retrieved"]))},
        ], max_tokens=220)
        return {"note": gen.text.strip(), "trace": _log(state, {"node": "write_note", "model": writer.name, "seconds": round(gen.seconds, 2)})}

    def check(state: TriageState) -> dict:
        cites = cited_ids(state["note"] or "")
        trig = {t["clause_id"] for t in state["triggered"]}
        result = {
            "cited": cites,
            "invalid": [c for c in cites if c not in state["retrieved"]],
            "triggered_not_cited": sorted(trig - set(cites)),
            "triggered_not_retrieved": sorted(trig - set(state["retrieved"])),
        }
        return {"citation_check": result, "trace": _log(state, {"node": "check", "invalid": result["invalid"]})}

    # ---------------------------------------------------------------- edges
    def after_extract(state: TriageState) -> str:
        if state.get("submission"):
            return "decide"
        return "repair" if state["attempts"] < MAX_ATTEMPTS else "human"

    g = StateGraph(TriageState)
    for name, fn in [("extract", extract), ("repair", repair), ("human", human), ("decide", decide),
                     ("retrieve", retrieve), ("write_note", write_note), ("check", check)]:
        g.add_node(name, fn)
    g.add_edge(START, "extract")
    g.add_conditional_edges("extract", after_extract, {"decide": "decide", "repair": "repair", "human": "human"})
    g.add_edge("repair", "extract")
    g.add_edge("human", END)
    g.add_edge("decide", "retrieve")
    g.add_edge("retrieve", "write_note")
    g.add_edge("write_note", "check")
    g.add_edge("check", END)
    return g.compile(checkpointer=checkpointer)


def triage_graph(email: str, extractor, retriever: Retriever, writer=None) -> TriageResult:
    """Run the graph and return the same TriageResult shape as agent.triage()."""
    t0 = time.perf_counter()
    final: dict[str, Any] = build_graph(extractor, retriever, writer).invoke({"email": email, "trace": []})
    trace = final.get("trace", []) + [{"node": "total", "seconds": round(time.perf_counter() - t0, 2)}]
    return TriageResult(
        status=final.get("status", "NEEDS_HUMAN"),
        decision=final.get("decision"),
        submission=final.get("submission"),
        triggered=final.get("triggered", []),
        retrieved=final.get("retrieved", []),
        note=final.get("note"),
        citation_check=final.get("citation_check"),
        trace=trace,
    )
