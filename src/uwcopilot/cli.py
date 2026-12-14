"""Command line entry point: `uwc <command>` (or `python -m uwcopilot.cli`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config


def _retriever(embedder: str):
    from .rag import Retriever, load_guidelines, make_embedder

    return Retriever(load_guidelines(config.GUIDELINES), make_embedder(embedder))


def _save(name: str, obj: dict) -> None:
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2))
    print(f"saved eval/results/{name}.json")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="uwc", description="Underwriting copilot: Llama LoRA + RAG")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate synthetic train/valid/test data")
    g.add_argument("--train", type=int, default=800)
    g.add_argument("--valid", type=int, default=100)
    g.add_argument("--test", type=int, default=100)
    g.add_argument("--seed", type=int, default=7)

    e = sub.add_parser("eval-extract", help="score an extractor on the test set")
    e.add_argument("--backend", default=config.EXTRACTOR)
    e.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for base model)")
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--retry", action="store_true", help="enable the self-repair retry")
    e.add_argument("--fewshot", type=int, default=0, help="number of worked examples in the prompt (e.g. 3)")
    e.add_argument("--postprocess", action="store_true", help="normalise dates and drop unknown risk factors in code")
    e.add_argument("--name", required=True, help="results file name, e.g. base or lora")

    r = sub.add_parser("eval-retrieval", help="retrieval recall and MRR")
    r.add_argument("--embedder", default=config.EMBEDDER)

    a = sub.add_parser("eval-answers", help="grounded answer citation accuracy")
    a.add_argument("--backend", default=config.WRITER)
    a.add_argument("--embedder", default=config.EMBEDDER)
    a.add_argument("--limit", type=int, default=None)

    c = sub.add_parser("compare", help="print markdown table of saved extraction results")
    c.add_argument("names", nargs="+")

    t = sub.add_parser("triage", help="triage one email file end to end")
    t.add_argument("email_file")
    t.add_argument("--embedder", default=config.EMBEDDER)
    t.add_argument("--no-writer", action="store_true", help="template note instead of LLM note")
    t.add_argument("--graph", action="store_true", help="run the LangGraph version of the agent")

    sub.add_parser("graph", help="print the LangGraph agent as a Mermaid diagram")

    q = sub.add_parser("ask", help="ask the guidelines a question")
    q.add_argument("question")
    q.add_argument("--line", default=None)
    q.add_argument("--embedder", default=config.EMBEDDER)

    args = p.parse_args(argv)

    if args.cmd == "generate":
        from .synth import write_dataset

        print(write_dataset(config.DATA, args.train, args.valid, args.test, args.seed))

    elif args.cmd == "eval-extract":
        from .evaluation import eval_extraction
        from .llm import make_backend

        res = eval_extraction(config.DATA / "test_gold.jsonl", make_backend(args.backend, args.adapter), args.limit, args.retry,
                              args.fewshot, args.postprocess)
        print(json.dumps({k: v for k, v in res.items() if k != "sample_failures"}, indent=2))
        _save(f"extract_{args.name}", res)

    elif args.cmd == "eval-retrieval":
        from .evaluation import eval_retrieval

        res = eval_retrieval(config.ROOT / "eval" / "rag_questions.jsonl", config.DATA / "test_gold.jsonl", _retriever(args.embedder))
        print(json.dumps(res, indent=2))
        _save("retrieval", res)

    elif args.cmd == "eval-answers":
        from .evaluation import eval_answers
        from .llm import make_backend

        res = eval_answers(config.ROOT / "eval" / "rag_questions.jsonl", _retriever(args.embedder), make_backend(args.backend), args.limit)
        print(json.dumps(res, indent=2))
        _save("answers", res)

    elif args.cmd == "compare":
        from .evaluation import to_markdown

        results = [json.loads((config.RESULTS / f"extract_{n}.json").read_text()) for n in args.names]
        print(to_markdown(results))

    elif args.cmd == "triage":
        from .llm import make_backend

        if args.graph:
            from .graph_agent import triage_graph as triage
        else:
            from .agent import triage
        adapter = config.ADAPTER if config.ADAPTER and Path(config.ADAPTER).exists() else None
        extractor = make_backend(config.EXTRACTOR, adapter)
        writer = None if args.no_writer else make_backend(config.WRITER)
        out = triage(Path(args.email_file).read_text(), extractor, _retriever(args.embedder), writer)
        print(json.dumps(out.to_dict(), indent=2))

    elif args.cmd == "graph":
        from .graph_agent import build_graph
        from .llm import MockBackend
        from .rag import HashEmbedder, Retriever, load_guidelines

        g = build_graph(MockBackend(lambda m: ""), Retriever(load_guidelines(config.GUIDELINES), HashEmbedder()))
        print(g.get_graph().draw_mermaid())

    elif args.cmd == "ask":
        from .llm import make_backend
        from .rag import ask

        print(json.dumps(ask(args.question, _retriever(args.embedder), make_backend(config.WRITER), line=args.line), indent=2))


if __name__ == "__main__":
    main()
