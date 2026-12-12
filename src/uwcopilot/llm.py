"""LLM backends behind one tiny interface.

- MLXBackend: Apple Silicon (Metal) via mlx-lm, optionally with a LoRA adapter.
- OllamaBackend: any machine running Ollama (e.g. a Linux box), no adapter.
- MockBackend: deterministic stand-in for tests and CI.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass
class Generation:
    text: str
    seconds: float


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

        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        kwargs = {}
        try:
            from mlx_lm.sample_utils import make_sampler

            kwargs["sampler"] = make_sampler(temp=0.0)  # greedy: reproducible evals
        except ImportError:
            pass
        t0 = time.perf_counter()
        text = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False, **kwargs)
        return Generation(text=text, seconds=time.perf_counter() - t0)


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
    raise ValueError(f"Unknown backend spec {spec!r}; use mlx:<model> or ollama:<model>")
