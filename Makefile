# Underwriting copilot. Mac (Apple Silicon) is the primary target.
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
PY ?= python
BASE ?= mlx-community/Llama-3.2-3B-Instruct-4bit
LIMIT ?=

.PHONY: fewshot postprocess ladder setup data baseline train eval-lora compare retrieval answers test serve fuse smoke demo \
        hard ladder-hard train-model models api-baseline curve report studio

# Models compared on the Mac Studio. TAG names the adapter folder and the results files.
QWEN3B ?= mlx-community/Qwen2.5-3B-Instruct-4bit
LLAMA8B ?= mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
ITERS ?= 300
SIZES ?= 50 100 200 400 800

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

# ------------------------------------------------------------------ harder evaluation (Mac Studio runbook)
hard:             ## 300 held-out emails with unseen wording, layouts and distractors (never trained on)
	uwc generate-hard

ladder-hard:      ## the cost ladder again, on the hard set (needs ./adapters from `make train`)
	uwc eval-extract --backend mlx:$(BASE) --set hard --name base_hard --label "Llama 3B zero-shot"
	uwc eval-extract --backend mlx:$(BASE) --set hard --postprocess --name postprocess_hard --label "+ code fixes"
	uwc eval-extract --backend mlx:$(BASE) --set hard --fewshot 3 --name fewshot_hard --label "few-shot (3)"
	uwc eval-extract --backend mlx:$(BASE) --set hard --adapter adapters --name lora_hard --label "Llama 3B + LoRA"
	uwc compare base_hard postprocess_hard fewshot_hard lora_hard

train-model:      ## make train-model MODEL=<hf id> TAG=<short name>: train, time it, score both test sets
	mkdir -p eval/logs
	/usr/bin/time -p mlx_lm.lora --config configs/lora.yaml --model $(MODEL) --iters $(ITERS) \
	  --adapter-path adapters_$(TAG) 2>&1 | tee eval/logs/train_$(TAG).txt
	uwc eval-extract --backend mlx:$(MODEL) --adapter adapters_$(TAG) --set standard --name $(TAG)_lora --label "$(TAG) + LoRA"
	uwc eval-extract --backend mlx:$(MODEL) --adapter adapters_$(TAG) --set hard --name $(TAG)_lora_hard --label "$(TAG) + LoRA"
	uwc eval-extract --backend mlx:$(MODEL) --set hard --name $(TAG)_base_hard --label "$(TAG) zero-shot"

models:           ## Llama 3B (same run as the Mac mini, for the speed comparison), Qwen 3B and Llama 8B
	$(MAKE) train-model MODEL=$(BASE) TAG=llama3b
	$(MAKE) train-model MODEL=$(QWEN3B) TAG=qwen3b
	$(MAKE) train-model MODEL=$(LLAMA8B) TAG=llama8b
	uwc compare llama3b_base_hard llama3b_lora_hard qwen3b_base_hard qwen3b_lora_hard llama8b_base_hard llama8b_lora_hard

api-baseline:     ## pay per token baseline on the hard set (needs ANTHROPIC_API_KEY; synthetic data only)
	uwc eval-extract --backend anthropic:claude-haiku-5-5 --set hard --name haiku_hard --label "Haiku 5.5 zero-shot"
	uwc eval-extract --backend anthropic:claude-haiku-5-5 --set hard --fewshot 3 --name haiku_fewshot_hard --label "Haiku 5.5 few-shot"

curve:            ## learning curve: train on 50..800 examples (3 epochs each), score on the hard set
	for n in $(SIZES); do \
	  uwc subset --n $$n --out data/lc_$$n && \
	  mlx_lm.lora --config configs/lora.yaml --data data/lc_$$n --iters $$(( n * 3 / 4 )) \
	    --adapter-path adapters_lc_$$n 2>&1 | tail -3 && \
	  uwc eval-extract --backend mlx:$(BASE) --adapter adapters_lc_$$n --set hard --name lc$${n}_hard \
	    --label "$$n examples" ; \
	done
	uwc curve

report:           ## every table in one go, for the README
	-uwc compare base_hard postprocess_hard fewshot_hard lora_hard
	-uwc compare llama3b_lora_hard qwen3b_lora_hard llama8b_lora_hard haiku_hard haiku_fewshot_hard
	-uwc curve

studio:           ## everything except the API baseline, in order; leave it overnight
	$(MAKE) data hard
	$(MAKE) models
	rm -rf adapters && cp -R adapters_llama3b adapters
	$(MAKE) ladder-hard
	$(MAKE) answers
	$(MAKE) curve
	$(MAKE) report
