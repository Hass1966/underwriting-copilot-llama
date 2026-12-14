# Underwriting copilot. Mac (Apple Silicon) is the primary target.
PY ?= python
BASE ?= mlx-community/Llama-3.2-3B-Instruct-4bit
LIMIT ?=

.PHONY: fewshot postprocess ladder setup data baseline train eval-lora compare retrieval answers test serve fuse smoke demo

setup:            ## install with Mac extras
	$(PY) -m pip install -e ".[mac,dev]"

data:             ## synthetic train/valid/test
	uwc generate

baseline:         ## zero-shot base model on the test set
	uwc eval-extract --backend mlx:$(BASE) --name base $(if $(LIMIT),--limit $(LIMIT))

fewshot:          ## base model with 3 worked examples in the prompt
	uwc eval-extract --backend mlx:$(BASE) --fewshot 3 --name fewshot $(if $(LIMIT),--limit $(LIMIT))

postprocess:      ## base model + deterministic date/vocabulary fixes in code
	uwc eval-extract --backend mlx:$(BASE) --postprocess --name postprocess $(if $(LIMIT),--limit $(LIMIT))

ladder:           ## the full cost ladder table
	uwc compare base postprocess fewshot lora

smoke:            ## 30 iteration training run to check memory and data format (~2 min)
	mlx_lm.lora --config configs/lora.yaml --iters 30 --adapter-path adapters_smoke

train:            ## full LoRA fine-tune (~30-60 min on M2 Pro)
	mlx_lm.lora --config configs/lora.yaml 2>&1 | tee eval/train_log.txt

eval-lora:        ## fine-tuned model on the test set
	uwc eval-extract --backend mlx:$(BASE) --adapter adapters --name lora $(if $(LIMIT),--limit $(LIMIT))

compare:
	uwc compare base lora

retrieval:        ## retrieval recall@k / MRR, no LLM needed
	uwc eval-retrieval

answers:          ## grounded answers: citation accuracy
	uwc eval-answers $(if $(LIMIT),--limit $(LIMIT))

test:
	pytest -q

demo:             ## side by side demo: plain vs fine-tuned vs RAG on :7860
	GRADIO_ANALYTICS_ENABLED=False $(PY) -m uwcopilot.demo

serve:
	uvicorn uwcopilot.api:app --port 8000

fuse:             ## merge adapter into a standalone model (for Ollama / deployment)
	mlx_lm.fuse --model $(BASE) --adapter-path adapters --save-path fused_model
