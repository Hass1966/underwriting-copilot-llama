"""LLM backends behind one tiny interface.

- MLXBackend: Apple Silicon (Metal) via mlx-lm, optionally with a LoRA adapter.
- OllamaBackend: any machine running Ollama (e.g. a Linux box), no adapter.
- AnthropicBackend: a pay per token API baseline (Claude), to compare cost and
  accuracy with the local fine-tune. Send only synthetic data to it.
- MockBackend: deterministic stand-in for tests and CI.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass
class Generation:
    text: str
    seconds: float
    tokens_in: int = 0
    tokens_out: int = 0


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict], max_tokens: int = 400) -> Generation: ...


class MLXBackend:
    def __init__(self, model: str, adapter_path: str | None = None):
        from mlx_lm import load  # imported lazily: Mac only

        self.name = f"mlx:{model}" + (f"+{adapter_path}" if adapter_path else "")
        self.model, self.tokenizer = load(model, adapter_path=adapter_path)

    def chat(self, messages: list[dict], max_tokens: int = 400) -> Generation:
        from mlx_lm import generate

        try:
            prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        except Exception:  # some templates (e.g. Mistral) reject a system role: fold it into the first user turn
            prompt = self.tokenizer.apply_chat_template(merge_system(messages), add_generation_prompt=True, tokenize=False)
        kwargs = {}
        try:
            from mlx_lm.sample_utils import make_sampler

            kwargs["sampler"] = make_sampler(temp=0.0)  # greedy: reproducible evals
        except ImportError:
            pass
        t0 = time.perf_counter()
        text = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False, **kwargs)
        secs = time.perf_counter() - t0
        return Generation(text=text, seconds=secs, tokens_in=len(self.tokenizer.encode(prompt)),
                          tokens_out=len(self.tokenizer.encode(text)))


def merge_system(messages: list[dict]) -> list[dict]:
    """Fold a system message into the first user message, for chat templates without a system role."""
    if not messages or messages[0]["role"] != "system":
        return messages
    sys, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
    for m in rest:
        if m["role"] == "user":
            m["content"] = f"{sys}\n\n{m['content']}"
            break
    return rest


class AnthropicBackend:
    """Claude through the Messages API. Needs ANTHROPIC_API_KEY. Records tokens so cost can be compared.

    price_per_mtok is (input, output) USD per million tokens; override with UWC_PRICE_IN / UWC_PRICE_OUT
    if the list price has changed.
    """

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str = "claude-haiku-5-5"):
        self.name = f"anthropic:{model}"
        self.model = model
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise SystemExit("Set ANTHROPIC_API_KEY to run the API baseline (synthetic data only).")
        self.price_per_mtok = (float(os.getenv("UWC_PRICE_IN", "0.10")), float(os.getenv("UWC_PRICE_OUT", "0.50")))

    def request_body(self, messages: list[dict], max_tokens: int) -> dict:
        # Newer Claude models reason before answering, and those reasoning tokens count against
        # max_tokens. The 400 used for local models cut the JSON off mid-object, so give the API
        # model room (UWC_API_MAX_TOKENS). The extra tokens are billed and show in the cost figures.
        max_tokens = max(max_tokens, int(os.getenv("UWC_API_MAX_TOKENS", "4096")))
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        # Newer Claude models reject `temperature`; they are not seeded like the local greedy runs,
        # so API results can vary slightly between runs.
        body = {"model": self.model, "max_tokens": max_tokens,
                "messages": [m for m in messages if m["role"] != "system"]}
        if system:
            body["system"] = system
        return body

    def chat(self, messages: list[dict], max_tokens: int = 400) -> Generation:
        req = urllib.request.Request(self.URL, data=json.dumps(self.request_body(messages, max_tokens)).encode(), headers={
            "x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:  # show the API's own explanation, not just the status code
            detail = e.read().decode(errors="replace")
            raise SystemExit(f"Anthropic API error {e.code}: {detail}") from None
        text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
        if out.get("stop_reason") == "max_tokens":
            text += "\n[truncated: stop_reason=max_tokens]"
        u = out.get("usage", {})
        return Generation(text=text, seconds=time.perf_counter() - t0,
                          tokens_in=u.get("input_tokens", 0), tokens_out=u.get("output_tokens", 0))


class OllamaBackend:
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.name = f"ollama:{model}"
        self.model, self.host = model, host.rstrip("/")

    def chat(self, messages: list[dict], max_tokens: int = 400) -> Generation:
        body = json.dumps({
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": 0, "num_predict": max_tokens},
        }).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read())
        return Generation(text=out["message"]["content"], seconds=time.perf_counter() - t0)


class MockBackend:
    """Returns whatever `fn(messages)` returns. Used in tests."""

    def __init__(self, fn: Callable[[list[dict]], str], name: str = "mock"):
        self.fn, self.name = fn, name

    def chat(self, messages: list[dict], max_tokens: int = 400) -> Generation:
        t0 = time.perf_counter()
        return Generation(text=self.fn(messages), seconds=time.perf_counter() - t0)


def make_backend(spec: str, adapter_path: str | None = None) -> LLM:
    """spec examples: 'mlx:mlx-community/Llama-3.2-3B-Instruct-4bit', 'ollama:llama3.1:8b'."""
    kind, _, model = spec.partition(":")
    if kind == "mlx":
        return MLXBackend(model, adapter_path)
    if kind == "ollama":
        if adapter_path:
            raise ValueError("Ollama backend does not load LoRA adapters here; fuse and import the model instead")
        return OllamaBackend(model)
    if kind == "anthropic":
        return AnthropicBackend(model or "claude-haiku-5-5")
    raise ValueError(f"Unknown backend spec {spec!r}; use mlx:<model>, ollama:<model> or anthropic:<model>")
