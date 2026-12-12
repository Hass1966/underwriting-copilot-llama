"""Side by side demo: plain Llama vs fine-tuned Llama vs plain Llama + RAG.

Run:  make demo   (or: python -m uwcopilot.demo)
Opens http://127.0.0.1:7860. All models load once at startup.

Tab 1 Extraction:  fine-tuning fixes FORMAT and VOCABULARY.
Tab 2 Guidelines:  RAG fixes KNOWLEDGE; fine-tuning does not.
Tab 3 Triage:      the full pipeline, rules engine decides, trace shown.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import config
from .agent import triage
from .extract import extract
from .prompts import ASK_SYSTEM
from .rag import CITE_RE, Retriever, load_guidelines, make_embedder
from .schema import FIELD_ORDER

PLAIN_ASK_SYSTEM = """You answer questions about our specialty insurance underwriting guidelines.
Cite the relevant guideline clause IDs in square brackets. Keep answers under 80 words."""

DEMO_QUESTIONS = [
    "Can we write a cyber risk that has no MFA on remote access?",
    "One building on a property schedule is vacant. Can we quote?",
    "Shipments transit the Red Sea. What do I need to do?",
    "What limit can I bind for professional indemnity without referral?",
    "The insured had four claims in five years. Does that matter?",
]


def load_samples(n: int = 5) -> list[dict]:
    gold = config.DATA / "test_gold.jsonl"
    if gold.exists():
        rows = [json.loads(l) for l in gold.read_text().splitlines()[:n]]
    else:
        from .rules import evaluate
        from .synth import generate

        rows = [{"email": e.email, "gold": e.submission.to_target_dict(),
                 "decision": evaluate(e.submission).decision.value} for e in generate(n, seed=99)]
    return rows


# ------------------------------------------------------------------ scoring
def score_extraction(llm, email: str, gold: dict | None) -> tuple[str, str]:
    r = extract(email, llm, retry=False)
    pred = r.submission.to_target_dict() if r.submission else r.data
    shown = json.dumps(pred, indent=2) if pred else r.raw.strip()
    badges = [
        ("valid JSON", r.json_valid),
        ("schema valid", r.submission is not None),
    ]
    lines = [f"{'✅' if ok else '❌'} {name}" for name, ok in badges]
    if gold and pred:
        fields = [f for f in FIELD_ORDER if f != "risk_factors"]
        hits = sum(str(pred.get(f)).lower() == str(gold[f]).lower() for f in fields)
        rf_ok = sorted(pred.get("risk_factors") or []) == sorted(gold["risk_factors"]) if isinstance(pred.get("risk_factors"), list) else False
        lines.append(f"{'✅' if hits == len(fields) else '⚠️'} fields correct: {hits}/{len(fields)}")
        lines.append(f"{'✅' if rf_ok else '❌'} risk factors match")
    if r.error and not r.submission:
        lines.append(f"error: `{r.error[:140]}`")
    lines.append(f"⏱ {r.seconds:.1f}s")
    return shown, "  \n".join(lines)


def score_answer(text: str, valid_ids: set[str], retrieved: list[str] | None) -> str:
    cites = sorted(set(CITE_RE.findall(text)))
    invented = [c for c in cites if c not in valid_ids]
    lines = [f"citations: {', '.join(cites) if cites else 'none'}"]
    lines.append(f"❌ invented clause IDs: {', '.join(invented)}" if invented else ("✅ no invented clause IDs" if cites else "⚠️ no citations"))
    if retrieved is not None:
        unsupported = [c for c in cites if c not in retrieved]
        lines.append("✅ all citations were retrieved" if cites and not unsupported else ("⚠️ cites clauses not retrieved" if unsupported else ""))
    return "  \n".join(l for l in lines if l)


# ------------------------------------------------------------------ app
def build_demo(plain, tuned, retriever: Retriever, samples: list[dict]):
    import gradio as gr

    valid_ids = {c.clause_id for c in retriever.chunks}
    guideline_context = "\n".join(c.rendered for c in retriever.chunks[:6])
    sample_labels = [f"{i + 1}. {s['gold']['insured_name']} ({s['gold']['line_of_business']})" for i, s in enumerate(samples)]

    def pick_sample(label):
        return samples[sample_labels.index(label)]["email"] if label in sample_labels else ""

    def gold_for(email):
        return next((s["gold"] for s in samples if s["email"].strip() == email.strip()), None)

    def run_extraction(email):
        gold = gold_for(email)
        a = score_extraction(plain, email, gold)
        b = score_extraction(tuned, email, gold)
        # Plain + RAG: same base model, guideline context added. Shows RAG does not fix format.
        class _WithContext:
            name = plain.name + "+context"

            def chat(self, messages, max_tokens=400):
                m = [dict(messages[0], content=messages[0]["content"] + "\n\nReference guidelines:\n" + guideline_context)] + messages[1:]
                return plain.chat(m, max_tokens)

        c = score_extraction(_WithContext(), email, gold)
        return a[0], a[1], b[0], b[1], c[0], c[1]

    def run_question(q, line):
        line = None if line == "any" else line
        plain_msgs = [{"role": "system", "content": PLAIN_ASK_SYSTEM}, {"role": "user", "content": q}]
        a = plain.chat(plain_msgs, 200).text.strip()
        b = tuned.chat(plain_msgs, 200).text.strip()
        hits = retriever.search(q, k=4, line=line)
        ctx = "\n".join(ch.rendered for ch, _ in hits)
        retrieved = [ch.clause_id for ch, _ in hits]
        c = plain.chat([{"role": "system", "content": ASK_SYSTEM},
                        {"role": "user", "content": f"Guideline clauses:\n{ctx}\n\nQuestion: {q}"}], 200).text.strip()
        return (a, score_answer(a, valid_ids, None), b, score_answer(b, valid_ids, None),
                c, score_answer(c, valid_ids, retrieved) + f"  \nretrieved: {', '.join(retrieved)}")

    def run_triage(email):
        out = triage(email, tuned, retriever, plain)
        gold = gold_for(email)
        head = f"## {out.decision or 'NEEDS HUMAN'}"
        if gold:
            exp = next(s["decision"] for s in samples if s["gold"] == gold)
            head += f"  \nexpected: **{exp}** {'✅' if exp == out.decision else '❌'}"
        trig = "\n".join(f"- **{t['clause_id']}** ({t['effect']}): {t['message']}" for t in out.triggered) or "- none"
        return head + "\n\n**Rules triggered**\n" + trig, out.note or "", out.citation_check, out.trace

    with gr.Blocks(title="Underwriting Copilot: fine-tuning vs RAG") as demo:
        gr.Markdown("# Underwriting Copilot\nLlama 3.2 3B on a Mac mini: **plain** vs **fine-tuned (LoRA)** vs **plain + RAG**. Synthetic data only.")

        with gr.Tab("1. Extraction (fine-tuning wins)"):
            gr.Markdown("Messy broker email to strict JSON. *Fine-tuning teaches behaviour: format and vocabulary.*")
            with gr.Row():
                pick = gr.Dropdown(sample_labels, label="Sample submission", value=sample_labels[0] if sample_labels else None)
                go1 = gr.Button("Run all three", variant="primary")
            email = gr.Textbox(value=samples[0]["email"] if samples else "", lines=10, label="Broker email (editable)")
            pick.change(pick_sample, pick, email)
            with gr.Row():
                outs1 = []
                for title in ["Plain Llama", "Fine-tuned Llama (LoRA)", "Plain Llama + guideline context"]:
                    with gr.Column():
                        gr.Markdown(f"### {title}")
                        o = gr.Code(language="json", label="output")
                        s = gr.Markdown()
                        outs1 += [o, s]
            go1.click(run_extraction, email, outs1)

        with gr.Tab("2. Guidelines Q&A (RAG wins)"):
            gr.Markdown("Questions about *our* underwriting rules. *Fine-tuning does not teach facts; RAG supplies them with citations.*")
            with gr.Row():
                q = gr.Dropdown(DEMO_QUESTIONS, value=DEMO_QUESTIONS[0], allow_custom_value=True, label="Question", scale=4)
                lob = gr.Dropdown(["any", "cyber", "property", "marine_cargo", "professional_indemnity"], value="any", label="Line filter", scale=1)
                go2 = gr.Button("Ask all three", variant="primary", scale=1)
            with gr.Row():
                outs2 = []
                for title in ["Plain Llama", "Fine-tuned Llama (LoRA)", "Plain Llama + RAG"]:
                    with gr.Column():
                        gr.Markdown(f"### {title}")
                        o = gr.Textbox(lines=8, label="answer")
                        s = gr.Markdown()
                        outs2 += [o, s]
            go2.click(run_question, [q, lob], outs2)

        with gr.Tab("3. End to end triage"):
            gr.Markdown("Fine-tuned extraction → **rules engine decides** → RAG retrieval → grounded note → citation check.")
            with gr.Row():
                pick3 = gr.Dropdown(sample_labels, label="Sample submission", value=sample_labels[0] if sample_labels else None)
                go3 = gr.Button("Triage", variant="primary")
            email3 = gr.Textbox(value=samples[0]["email"] if samples else "", lines=8, label="Broker email")
            pick3.change(pick_sample, pick3, email3)
            with gr.Row():
                decision = gr.Markdown()
                note = gr.Textbox(lines=6, label="Referral note (LLM, grounded)")
            with gr.Row():
                check = gr.JSON(label="Citation check")
                trace = gr.JSON(label="Trace")
            go3.click(run_triage, email3, [decision, note, check, trace])

    return demo


def main() -> None:
    from .llm import make_backend

    adapter = config.ADAPTER if config.ADAPTER and Path(config.ADAPTER).exists() else None
    if adapter is None:
        raise SystemExit("No adapter found at ./adapters. Run `make train` first (or set UWC_ADAPTER).")
    print("Loading plain model...")
    plain = make_backend(config.EXTRACTOR)
    print("Loading fine-tuned model...")
    tuned = make_backend(config.EXTRACTOR, adapter)
    print("Indexing guidelines...")
    retriever = Retriever(load_guidelines(config.GUIDELINES), make_embedder(config.EMBEDDER))
    print("Warming up...")  # first generation compiles Metal kernels; do it before the call, not during
    for m in (plain, tuned):
        m.chat([{"role": "user", "content": "Say ok."}], 5)
    build_demo(plain, tuned, retriever, load_samples()).launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
