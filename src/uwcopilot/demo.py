"""Side by side demo: plain Llama vs fine-tuned Llama vs plain Llama + RAG.

Run:  make demo   (or: python -m uwcopilot.demo)
Opens http://127.0.0.1:7860. All models load once at startup.

Tab 1 Extraction:  fine-tuning fixes FORMAT and VOCABULARY.
Tab 2 Guidelines:  RAG fixes KNOWLEDGE; fine-tuning does not.
Tab 3 Triage:      the full pipeline, rules engine decides, trace shown.
Tab 4 Results:     every saved evaluation as bars with 95% ranges, ready for screenshots.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import config
from .agent import triage
from .extract import extract
from .rag import CITE_RE, Retriever, ask, grounding_checks, load_guidelines, make_embedder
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
    rows: list[dict] = []
    gold = config.DATA / "test_gold.jsonl"
    hard = config.GOLD["hard"]
    if hard.exists():  # hard examples first: one per layout, so the demo shows the difficult cases
        seen = set()
        for l in hard.read_text().splitlines():
            r = json.loads(l)
            layout = next((t for t in r["tags"] if t in ("table", "texting", "reply_chain", "narrative")), "")
            if layout not in seen:
                seen.add(layout)
                rows.append(dict(r, set="hard"))
    if gold.exists():
        rows += [dict(json.loads(l), set="standard") for l in gold.read_text().splitlines()[:n]]
    else:
        from .rules import evaluate
        from .synth import generate

        rows = [{"email": e.email, "gold": e.submission.to_target_dict(), "set": "standard",
                 "decision": evaluate(e.submission).decision.value} for e in generate(n, seed=99)]
    return rows


def environment_label(model: str) -> str:
    from .evaluation import environment

    env = environment()
    name = model.split("/")[-1].replace("-Instruct-4bit", "").replace("-", " ")
    return f"{name} on {env['chip']} ({env['ram']}), MLX on Metal"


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


def score_answer(text: str, valid_ids: set[str], retrieved: list[str] | None, chunks=None) -> str:
    cites = sorted(set(CITE_RE.findall(text)))
    invented = [c for c in cites if c not in valid_ids]
    lines = [f"citations: {', '.join(cites) if cites else 'none'}"]
    lines.append(f"❌ invented clause IDs: {', '.join(invented)}" if invented else ("✅ no invented clause IDs" if cites else "⚠️ no citations"))
    if retrieved is not None:
        unsupported = [c for c in cites if c not in retrieved]
        lines.append("✅ all citations were retrieved" if cites and not unsupported else ("⚠️ cites clauses not retrieved" if unsupported else ""))
    if chunks is not None:
        g = grounding_checks(text, chunks, retrieved if retrieved is not None else [c.clause_id for c in chunks])
        if g["ungrounded"]:
            lines.append("❌ ungrounded: answers without citing any clause")
        if g["unsupported_numbers"]:
            lines.append("❌ amounts not in the cited clause: " + ", ".join(f"{n:,}" for n in g["unsupported_numbers"]))
        elif cites:
            lines.append("✅ amounts match the cited clause")
    return "  \n".join(l for l in lines if l)


def results_html() -> str:
    """Saved evaluations as horizontal bars (decision accuracy) with the 95% range, grouped by test set."""
    files = sorted(config.RESULTS.glob("extract_*.json")) if config.RESULTS.exists() else []
    if not files:
        return "<p>No results yet. Run <code>make studio</code> or the eval targets, then reload.</p>"
    groups: dict[str, list[dict]] = {}
    seen = set()
    for f in files:
        if "debug" in f.name:
            continue
        r = json.loads(f.read_text())
        key = (r["model"], r.get("test_set"))
        if key in seen:  # the same model on the same test set, saved twice under different names
            continue
        seen.add(key)
        if f.name.startswith("extract_lc"):
            name = "Learning curve (Llama 3B, 3 epochs), hard held-out set"
        elif "hard" in r.get("test_set", ""):
            name = "Hard held-out set"
        else:
            name = "Standard test set"
        groups.setdefault(name, []).append(r)
    css = ("<style>.rb{font:14px system-ui;margin:4px 0 22px}.rr{display:grid;grid-template-columns:200px 1fr 230px;"
           "gap:10px;align-items:center;margin:5px 0}.rt{background:#eef1f5;border-radius:4px;height:18px;position:relative}"
           ".rf{background:#257de0;height:18px;border-radius:4px}.rc{position:absolute;top:-3px;height:24px;"
           "border-left:2px solid #191919;border-right:2px solid #191919}.rv{font-variant-numeric:tabular-nums}"
           ".rtab td,.rtab th{padding:4px 18px 4px 0;text-align:left}</style>")
    out = [css]
    rank = {"Hard held-out set": 0, "Standard test set": 2}
    for set_name, rs in sorted(groups.items(), key=lambda g: rank.get(g[0], 1)):
        out.append(f"<h3>{set_name}: decision accuracy, with 95% range</h3><div class='rb'>")
        order = (lambda r: int(r.get("label", "0").split()[0])) if set_name.startswith("Learning") else (
            lambda r: r["decision_accuracy_end_to_end"])
        for r in sorted(rs, key=order):
            acc = r["decision_accuracy_end_to_end"]
            lo, hi = r.get("decision_accuracy_ci95", [acc, acc])
            label = r.get("label") or r["model"].split("/")[-1]
            cost = r.get("cost_usd_per_1k_calls")
            extra = f" · ${cost}/1k calls" if cost else f" · {r['latency_mean_s']}s"
            out.append(f"<div class='rr'><div>{label}</div><div class='rt'><div class='rf' style='width:{acc * 100:.1f}%'></div>"
                       f"<div class='rc' style='left:{lo * 100:.1f}%;width:{(hi - lo) * 100:.1f}%'></div></div>"
                       f"<div class='rv'>{acc:.0%} (n={r['n']}){extra}</div></div>")
        out.append("</div>")
    hard = [r for r in groups.get("Hard held-out set", [])
            if r.get("decision_accuracy_by_tag") and not r["model"].startswith("anthropic")]
    if hard:
        best = max(hard, key=lambda r: r["decision_accuracy_end_to_end"])
        rows = "".join(f"<tr><td>{t}</td><td>{v['accuracy']:.0%}</td><td>{v['n']}</td></tr>"
                       for t, v in best["decision_accuracy_by_tag"].items())
        out.append(f"<h3>Where the best local model still fails: {best.get('label') or best['model']}</h3>"
                   f"<table class='rtab'><tr><th>difficulty</th><th>decision accuracy</th><th>emails</th></tr>{rows}</table>")
    return "".join(out)


# ------------------------------------------------------------------ app
def build_demo(plain, tuned, retriever: Retriever, samples: list[dict]):
    import gradio as gr

    valid_ids = {c.clause_id for c in retriever.chunks}
    guideline_context = "\n".join(c.rendered for c in retriever.chunks[:6])
    sample_labels = [f"{i + 1}. [{s.get('set', 'standard')}] {s['gold']['insured_name']} ({s['gold']['line_of_business']})"
                     + (f" {', '.join(t for t in s.get('tags', []) if t != 'unseen_wording')}" if s.get("tags") else "")
                     for i, s in enumerate(samples)]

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
        chunks = retriever.chunks
        a = plain.chat(plain_msgs, 200).text.strip()
        b = tuned.chat(plain_msgs, 200).text.strip()
        out = ask(q, retriever, plain, line=line)
        c, retrieved = out["answer"], out["retrieved"]
        note = ("  \n⚠️ the model refused although a clause was retrieved: showing that clause for review"
                if out["fallback"] else "")
        return (a, score_answer(a, valid_ids, None, chunks), b, score_answer(b, valid_ids, None, chunks),
                c, score_answer(out["model_answer"] if not out["fallback"] else c, valid_ids, retrieved, chunks)
                + note + f"  \nretrieved: {', '.join(retrieved)}")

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
        gr.Markdown(f"# Underwriting Copilot\n{environment_label(config.BASE_MODEL)}: **plain** vs **fine-tuned (LoRA)** "
                    "vs **plain + RAG**. Synthetic data only.")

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
                for title, sub in [("Plain Llama", "no guidelines, no retrieval"),
                                   ("Fine-tuned Llama (LoRA)", "for comparison only: production routes questions to the base model"),
                                   ("Plain Llama + RAG", "what production uses, with grounding checks")]:
                    with gr.Column():
                        gr.Markdown(f"### {title}\n<small>{sub}</small>")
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

        with gr.Tab("4. Results"):
            gr.Markdown("Every saved evaluation. Bars show decision accuracy; the black bracket is the 95% range, "
                        "which shrinks as the test set grows. Machine: " + environment_label(config.BASE_MODEL))
            res = gr.HTML(results_html())
            gr.Button("Reload results").click(results_html, None, res)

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
