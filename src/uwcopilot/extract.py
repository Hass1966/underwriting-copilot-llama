"""Structured extraction with validation and one self-repair retry."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from .llm import LLM
from .prompts import extraction_messages
from .schema import Submission


def parse_json_object(text: str) -> dict:
    """Pull the first balanced {...} object out of model output."""
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object in output")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unbalanced JSON object in output")


@dataclass
class ExtractionResult:
    submission: Submission | None
    raw: str
    json_valid: bool
    error: str | None
    attempts: int
    seconds: float
    data: dict | None = field(default=None)


def extract(email: str, llm: LLM, retry: bool = True) -> ExtractionResult:
    messages = extraction_messages(email)
    total, attempts, last_err, raw, data, json_ok = 0.0, 0, None, "", None, False
    for _ in range(2 if retry else 1):
        attempts += 1
        gen = llm.chat(messages, max_tokens=400)
        total += gen.seconds
        raw = gen.text
        try:
            data = parse_json_object(raw)
            json_ok = True
            sub = Submission.model_validate(data)
            return ExtractionResult(sub, raw, True, None, attempts, total, data)
        except (ValueError, ValidationError) as e:
            last_err = str(e).splitlines()[0] if isinstance(e, ValueError) and not isinstance(e, ValidationError) else str(e)
            # Self-repair: show the model its output and the validation error once.
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That output failed validation:\n{last_err[:800]}\nReturn the corrected JSON object only."},
            ]
    return ExtractionResult(None, raw, json_ok, last_err, attempts, total, data)
