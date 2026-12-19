# Mac Studio runbook

Round two of the experiment: a harder test, more models, a learning curve and a pay per
token baseline. Written for an M2 Max with 64GB, but any Apple Silicon Mac with 32GB or
more will run it (the 8B model needs the most memory).

## What changed since round one

| Area | Round one | Round two |
|---|---|---|
| Test set | 30 to 100 emails from the training generator | plus 300 held-out emails with unseen wording, layouts and distractors (`make hard`) |
| Reporting | single percentages | 95% ranges, accuracy per difficulty, machine and memory recorded |
| Models | Llama 3.2 3B | plus Qwen 2.5 3B and Llama 3.1 8B (`make models`) |
| Training data | 800 examples | learning curve from 50 to 800 (`make curve`) |
| Cost | estimated | measured tokens and cost per 1,000 calls against Claude Haiku 5.5 (`make api-baseline`) |
| Grounded Q&A | citation check only | flags uncited answers and amounts missing from the cited clause; a refusal with a retrieved clause shows that clause for review |
| Demo | three tabs | hard examples in the pickers, grounding checks, and a Results tab with bars and ranges |

## One time setup

```bash
cd ~/Developer        # or wherever you keep code
git clone https://github.com/Hass1966/underwriting-copilot-llama
cd underwriting-copilot-llama
python3 -m venv .venv && source .venv/bin/activate
make setup
make test             # expect 30 passed
```

The first model command downloads each model from Hugging Face (about 2GB for each 3B
model, 4.5GB for the 8B). If a download asks for a token, run `hf auth login`.

## Run everything overnight

```bash
caffeinate -i make studio 2>&1 | tee eval/logs/studio.txt
```

Expect six to eight hours. It runs, in order: data, the hard set, three models (train,
time, score), the cost ladder on the hard set, grounded answers, the learning curve and
the summary tables. Each step saves JSON to `eval/results/`, so a stopped run can be
restarted from the step that failed.

## The API baseline (optional, a few dollars at most)

Only synthetic emails are sent.

```bash
export ANTHROPIC_API_KEY=...     # from console.anthropic.com
make api-baseline
```

## Look at the results

```bash
make report        # all tables as markdown
make demo          # http://127.0.0.1:7860, tab 4 shows every result as bars
```

## The Metal comparison

`eval/logs/train_llama3b.txt` ends with `real <seconds>`: the same 300 iteration run that took
about 45 minutes on the M2 Pro Mac mini. Every results file also records the chip and memory.
