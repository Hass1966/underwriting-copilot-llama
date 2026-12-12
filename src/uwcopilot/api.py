"""FastAPI service: POST /triage, POST /ask, GET /health.

Run:  uvicorn uwcopilot.api:app --port 8000
Models load once at startup; on a laptop this is a single process. In
production each model would sit behind its own inference endpoint.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .agent import triage
from .llm import make_backend
from .rag import Retriever, ask, load_guidelines, make_embedder

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    adapter = config.ADAPTER if config.ADAPTER and Path(config.ADAPTER).exists() else None
    STATE["extractor"] = make_backend(config.EXTRACTOR, adapter)
    STATE["writer"] = make_backend(config.WRITER)
    STATE["retriever"] = Retriever(load_guidelines(config.GUIDELINES), make_embedder(config.EMBEDDER))
    yield
    STATE.clear()


app = FastAPI(title="Underwriting Copilot", version="0.1.0", lifespan=lifespan)


class TriageIn(BaseModel):
    email: str = Field(min_length=20, max_length=20_000)


class AskIn(BaseModel):
    question: str = Field(min_length=5, max_length=1_000)
    line: str | None = None


@app.get("/health")
def health():
    return {"ok": bool(STATE), "extractor": getattr(STATE.get("extractor"), "name", None)}


@app.post("/triage")
def triage_endpoint(body: TriageIn):
    if not STATE:
        raise HTTPException(503, "models not loaded")
    return triage(body.email, STATE["extractor"], STATE["retriever"], STATE["writer"]).to_dict()


@app.post("/ask")
def ask_endpoint(body: AskIn):
    if not STATE:
        raise HTTPException(503, "models not loaded")
    return ask(body.question, STATE["retriever"], STATE["writer"], line=body.line)
