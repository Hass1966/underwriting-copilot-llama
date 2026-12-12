"""MCP server: exposes the copilot as tools any MCP client can call.

MCP (Model Context Protocol) is an open standard for connecting AI
applications to tools and data. This server speaks MCP over stdio, so Claude
Desktop, Claude Code, an IDE or any agent framework can discover and call:

  tools      extract_submission(email)        -> validated JSON
             triage_submission(email)         -> decision, rules, note, trace
             ask_guidelines(question, line?)  -> grounded answer with citations
             check_rules(submission_json)     -> rules engine only, no LLM
  resources  guidelines://index               -> list of clause IDs and titles
             guidelines://clause/{clause_id}  -> one clause's text

Run:   uwc-mcp            (stdio; normally launched by the MCP client, not by hand)
Debug: npx @modelcontextprotocol/inspector uwc-mcp
"""

from __future__ import annotations

import json
from pathlib import Path

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from . import config

mcp = MCPServer(
    "underwriting-copilot",
    instructions=(
        "Specialty insurance underwriting tools over FICTIONAL guidelines. "
        "Use triage_submission for broker emails, ask_guidelines for rule questions. "
        "Decisions come from a deterministic rules engine, not from the LLM."
    ),
)

# Models load lazily on first use (a client may only list tools). Tests inject mocks here.
_STATE: dict = {}


def _state() -> dict:
    if not _STATE:
        from .llm import make_backend
        from .rag import Retriever, load_guidelines, make_embedder

        adapter = config.ADAPTER if config.ADAPTER and Path(config.ADAPTER).exists() else None
        _STATE["extractor"] = make_backend(config.EXTRACTOR, adapter)
        _STATE["writer"] = make_backend(config.WRITER)
        _STATE["retriever"] = Retriever(load_guidelines(config.GUIDELINES), make_embedder(config.EMBEDDER))
    return _STATE


@mcp.tool()
def extract_submission(email: str) -> dict:
    """Extract a broker submission email into validated structured JSON (fine-tuned Llama)."""
    from .extract import extract

    r = extract(email, _state()["extractor"])
    return {"ok": r.submission is not None, "submission": r.submission.to_target_dict() if r.submission else None,
            "error": r.error, "attempts": r.attempts}


@mcp.tool()
def triage_submission(email: str, use_graph: bool = True) -> dict:
    """Triage a broker email end to end: extract, rules decision (ACCEPT/REFER/DECLINE),
    retrieve guideline clauses, write a cited referral note, and check the citations."""
    s = _state()
    if use_graph:
        from .graph_agent import triage_graph as run
    else:
        from .agent import triage as run
    return run(email, s["extractor"], s["retriever"], s["writer"]).to_dict()


@mcp.tool()
def ask_guidelines(question: str, line: str | None = None) -> dict:
    """Answer a question about the underwriting guidelines using RAG, with clause citations.
    line: optional filter, one of cyber, property, marine_cargo, professional_indemnity."""
    from .rag import ask

    s = _state()
    return ask(question, s["retriever"], s["writer"], line=line)


@mcp.tool()
def check_rules(submission_json: str) -> dict:
    """Run only the deterministic rules engine on an already structured submission (JSON string)."""
    from .rules import evaluate
    from .schema import Submission

    out = evaluate(Submission.model_validate(json.loads(submission_json)))
    return out.model_dump(mode="json")


@mcp.resource("guidelines://index")
def guideline_index() -> str:
    """All guideline clause IDs with titles."""
    from .rag import load_guidelines

    return "\n".join(f"{c.clause_id}\t{c.line}\t{c.title}" for c in load_guidelines(config.GUIDELINES))


@mcp.resource("guidelines://clause/{clause_id}")
def guideline_clause(clause_id: str) -> str:
    """The full text of one guideline clause, e.g. CY-2.1."""
    from .rag import load_guidelines

    for c in load_guidelines(config.GUIDELINES):
        if c.clause_id == clause_id:
            return c.rendered
    return f"Unknown clause {clause_id}"


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
