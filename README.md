# Underwriting Copilot: fine-tuned Llama + RAG on a Mac mini

A small, end-to-end specialty insurance triage assistant, built to answer one
practical question with evidence: **when should you fine-tune, when should you use
RAG, and when should neither the LLM nor the retriever make the decision?**

Everything runs locally on Apple Silicon (Metal via MLX). All data is synthetic and
fictional: no client code, data or guidelines.

## What it does

```
broker email ──► [1] Extract (Llama 3.2 3B + LoRA) ──► validated JSON (pydantic)
                        │ fails twice?                      │
                        └──► NEEDS_HUMAN                    ▼
                                              [2] Rules engine (deterministic)
                                                   ACCEPT / REFER / DECLINE
                                                            │
                        [3] Retrieve guideline clauses (Qdrant, clause level chunks)
                                                            │
                        [4] Write referral note (base Llama, grounded, cited)
                                                            │
                        [5] Citation check: invented IDs? triggered clauses missed?
```

| Concern | Technique | Why |
|---|---|---|
| Messy email to strict schema | **LoRA fine-tune** | A format and vocabulary problem. Fine-tuning teaches *behaviour*, it is cheap at 3B, and the output is exactly scoreable. |
| Underwriting guidelines | **RAG** | Knowledge that changes. Retrieval keeps it current and citable without retraining. |
| Accept / refer / decline | **Rules engine** | Binding decisions must be deterministic and auditable. The LLM only explains. |
| Hallucinated citations | **Post-check** | Every cited clause must have been retrieved; misses are reported. |
| Bad model output | **Self-repair retry, then human** | Validation errors are fed back once; never guess a decision. |

## Results

Measured on a Mac mini M2 Pro (16GB unified memory) with MLX on Metal, December 2026.
Test set: 30 synthetic broker emails, greedy decoding. Treat these as a learning
benchmark, not a production claim.

![Results: decision accuracy by approach and validation loss during training](docs/img/results.png)

### The cost ladder: cheapest fix first

| approach | schema valid | all fields exact | risk factor F1 | decision accuracy | latency mean (s) |
|---|---|---|---|---|---|
| zero-shot prompt | 10% | 10% | 0.50 | 10% | 2.2 |
| + post-processing in code | 93% | 37% | 0.52 | 63% | 2.2 |
| few-shot prompt (3 examples) | 83% | 53% | 0.75 | 80% | 3.1 |
| **LoRA fine-tune** | **100%** | **93%** | **0.96** | **100%** | **2.3** |

* **Code** fixed date formats for free but could not find risks the model missed.
* **Few-shot** raised risk recall to 0.96 but precision fell to 0.62 (false alarms), and
  about 900 extra prompt tokens made every call roughly 40% slower.
* **LoRA** got format and risk recall right with a short prompt, so latency stayed at baseline.

### Training

| setting | value |
|---|---|
| base model | `mlx-community/Llama-3.2-3B-Instruct-4bit` |
| method | LoRA, rank 8, top 16 layers, `mlx_lm.lora` |
| trainable parameters | 6.9M of 3.2B (0.216%) |
| run | 300 iterations, batch 4, about 45 minutes |
| validation loss | 0.417 at step 0, 0.022 at 100, 0.005 at 200, 0.004 at 300 |

The loss was flat after step 200, so 200 iterations would have been enough; going
further only starts to memorise. A 30 step smoke test (120 examples, about four
minutes) already lifted decision accuracy from 10% to 63%.

### What went wrong (and what it teaches)

* **Catastrophic forgetting.** The fine-tuned model lost general question answering
  and can loop on a phrase. Keep one base model and route each task to its own adapter.
* **Invented citations.** Plain and fine-tuned models both invent guideline limits and
  clause IDs. Only RAG answers from the real clause.
* **False refusal.** RAG sometimes answered "not covered" even when retrieval found the
  right clauses, so retrieval and generation need separate evals.

### Round two: a harder test (in progress)

The 100% above was measured on emails from the same generator as the training data, so it
may partly reflect learned templates. Round two adds 300 held-out emails with unseen wording,
layouts (tables, reply chains, text messages), distractor amounts and dates, and reassuring
statements that must not become risk factors. It also compares Qwen 2.5 3B and Llama 3.1 8B,
plots a learning curve from 50 to 800 examples, and measures a pay per token baseline.
Every result now carries a 95% range. See [docs/mac-studio-runbook.md](docs/mac-studio-runbook.md).

| retrieval (25 questions) | lexical hash baseline | bge-small-en-v1.5 (not yet run) |
|---|---|---|
| recall@1 | 0.68 | |
| recall@3 | 0.92 | |
| MRR@5 | 0.795 | |
| triggered clause recall (agent) | 1.0 | |

## Agent frameworks and MCP

* `agent.py` is plain Python; `graph_agent.py` is the same agent as a **LangGraph** state
  machine with a self-repair loop and a human hand-off node. A test proves they agree.
* `mcp_server.py` exposes extraction, triage, guideline Q&A and the rules engine as
  **MCP** tools and resources, usable from Claude Desktop, Claude Code or any MCP client.

See [docs/langgraph-and-mcp.md](docs/langgraph-and-mcp.md).

## Live demo

`make demo` opens a three column comparison at http://127.0.0.1:7860:

| Tab | Plain Llama | Fine-tuned (LoRA) | Plain + RAG | Lesson |
|---|---|---|---|---|
| 1. Extraction | loose, often invalid JSON | valid, schema exact | context does not fix format | Fine-tuning changes **behaviour** |
| 2. Guidelines Q&A | confident, uncited or invented clauses | still invents: it never learnt the rules | correct, cited, checked | RAG supplies **knowledge** |
| 3. Triage | | | | Rules engine decides; LLM explains |

Each answer is scored live: JSON and schema validity, fields correct against the
gold label, and invented citation detection.

## Run it (Mac, Apple Silicon)

```bash
python3 -m venv .venv && source .venv/bin/activate
make setup                 # pip install -e ".[mac,dev]"
make test                  # 20 tests, no model needed
make data                  # 800 train / 100 valid / 100 test, seeded
make baseline LIMIT=30     # zero-shot base model (quick check)
make smoke                 # 30 iterations: confirms memory + data format
make train                 # full LoRA, ~30-60 min on an M2 Pro 16GB
make eval-lora             # fine-tuned model on the test set
make baseline              # full baseline for a fair comparison
make postprocess           # cheapest fix: dates and vocabulary corrected in code
make fewshot               # prompt engineering: 3 worked examples
make ladder                # zero-shot vs post-processing vs few-shot vs LoRA
make compare               # markdown table: base vs lora
make retrieval             # dense retrieval metrics
make answers LIMIT=10      # grounded Q&A citation accuracy
uwc triage samples/email_1.txt           # add --graph for the LangGraph version
uwc graph                                # print the LangGraph diagram
make demo                  # side by side comparison UI on :7860
make serve                 # POST /triage, POST /ask on :8000
```

If the model download asks for access, accept the Llama 3.2 licence on Hugging Face
and run `huggingface-cli login`.

Other machines: set `UWC_EXTRACTOR=ollama:llama3.2:3b` and `UWC_WRITER=ollama:llama3.2:3b`
to run inference on Linux via Ollama (fuse the adapter with `make fuse` to use the
fine-tune there). Training targets MLX; the same JSONL works with Hugging Face PEFT.

## Training setup and why

| Choice | Value | Reason |
|---|---|---|
| Base model | Llama 3.2 3B Instruct, 4-bit | Fits 16GB with room for activations; 4-bit base makes it QLoRA |
| Adapted layers | top 16 of 28, rank 8, scale 20 | Format learning needs little capacity; small adapter (a few MB) |
| Loss | `mask_prompt: true` | Train on the JSON answer only, not the email |
| Data | 800 examples, 3 epochs | Narrow task; more data matters less than coverage of formats |
| Decoding | greedy (temp 0) | Reproducible evals, deterministic extraction |

## Repo map

```
src/uwcopilot/
  schema.py      pydantic contract, closed vocabularies
  synth.py       synthetic broker emails + gold labels (seeded)
  prompts.py     one source of truth for train and inference prompts
  llm.py         MLX / Ollama / Mock backends
  extract.py     JSON parsing, validation, self-repair retry
  rules.py       deterministic decision engine mapped to clause IDs
  rag.py         clause chunking, embedders, Qdrant retriever, grounded Q&A
  agent.py       orchestration with a step trace (plain Python)
  graph_agent.py the same agent in LangGraph
  mcp_server.py  MCP tools and resources
  evaluation.py  extraction, retrieval and answer metrics
  api.py         FastAPI service
  demo.py        Gradio side by side demo
data/guidelines/ fictional underwriting guidelines (25 clauses)
configs/lora.yaml
docs/architecture.md   how this would run in production on AWS
```

## Honest limitations

* Synthetic data is cleaner than real broker submissions (no attachments, no
  spreadsheets, no scanned PDFs). Real data would need OCR and document parsing.
* A 3B model is enough for extraction here; it is not enough for nuanced
  underwriting judgement, which is deliberately left to rules and humans.
* Not production hardened: no auth, rate limiting or on-call runbooks. See
  `docs/architecture.md` for what that would look like.

Built by Hassan Shuman with Claude Code as a pair programmer. Licence: MIT.
