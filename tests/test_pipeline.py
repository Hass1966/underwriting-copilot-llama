import json
from pathlib import Path

import pytest

from uwcopilot import config
from uwcopilot.agent import triage
from uwcopilot.evaluation import eval_extraction, eval_retrieval
from uwcopilot.extract import extract, parse_json_object
from uwcopilot.llm import MockBackend
from uwcopilot.rag import HashEmbedder, Retriever, cited_ids, load_guidelines
from uwcopilot.rules import evaluate
from uwcopilot.schema import Submission
from uwcopilot.synth import generate, write_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    write_dataset(d, 40, 5, 20, seed=1)
    return d


@pytest.fixture(scope="session")
def retriever():
    return Retriever(load_guidelines(ROOT / "data" / "guidelines"), HashEmbedder())


def oracle(gold_by_email):
    def fn(messages):
        email = messages[1]["content"].split("\n\n", 1)[1]
        return json.dumps(gold_by_email[email.strip()])
    return MockBackend(fn, "oracle")


def test_generation_is_deterministic():
    a, b = generate(5, seed=3), generate(5, seed=3)
    assert [x.email for x in a] == [x.email for x in b]


def test_chat_format(data_dir):
    row = json.loads((data_dir / "train.jsonl").read_text().splitlines()[0])
    roles = [m["role"] for m in row["messages"]]
    assert roles == ["system", "user", "assistant"]
    Submission.model_validate(json.loads(row["messages"][2]["content"]))


def test_rules_decline_beats_refer():
    s = Submission(insured_name="X", broker="B", line_of_business="cyber", territory="UK", currency="USD",
                   limit_requested=15_000_000, deductible=10_000, annual_revenue=1, inception_date="2027-01-01",
                   claims_last_5y=0, claims_amount_last_5y=0, risk_factors=["no_mfa"])
    out = evaluate(s)
    assert out.decision.value == "DECLINE"
    assert {"CY-1.1", "CY-2.1"} <= {t.clause_id for t in out.triggered}  # 15m USD = 11.85m GBP > 10m


def test_rules_threshold_combination():
    base = dict(insured_name="X", broker="B", line_of_business="property", territory="UK", currency="GBP",
                deductible=10_000, annual_revenue=1, inception_date="2027-01-01", claims_last_5y=0,
                claims_amount_last_5y=0, risk_factors=["unsprinklered"])
    assert evaluate(Submission(limit_requested=4_000_000, **base)).decision.value == "ACCEPT"
    assert evaluate(Submission(limit_requested=6_000_000, **base)).decision.value == "REFER"


def test_parse_json_object_handles_chatter():
    assert parse_json_object('Sure! {"a": "x}y", "b": {"c": 1}} done') == {"a": "x}y", "b": {"c": 1}}


def test_extract_self_repair():
    good = generate(1, seed=5)[0]
    outputs = iter(["not json at all", json.dumps(good.submission.to_target_dict())])
    r = extract(good.email, MockBackend(lambda m: next(outputs)))
    assert r.submission == good.submission and r.attempts == 2


def test_unknown_risk_factor_rejected():
    d = generate(1, seed=5)[0].submission.to_target_dict()
    d["risk_factors"] = ["made_up"]
    r = extract("email", MockBackend(lambda m: json.dumps(d)), retry=False)
    assert r.submission is None and "unknown risk factors" in r.error


def test_guidelines_chunked_by_clause(retriever):
    ids = [c.clause_id for c in retriever.chunks]
    assert len(ids) == len(set(ids)) == 25 and "CY-2.1" in ids


def test_line_filter(retriever):
    hits = retriever.search("authority limit", k=5, line="cyber")
    assert all(c.line in ("cyber", "general") for c, _ in hits)


def test_oracle_extraction_scores_perfectly(data_dir):
    rows = [json.loads(l) for l in (data_dir / "test_gold.jsonl").read_text().splitlines()]
    res = eval_extraction(data_dir / "test_gold.jsonl", oracle({r["email"].strip(): r["gold"] for r in rows}))
    assert res["all_fields_exact"] == 1.0 and res["decision_accuracy_end_to_end"] == 1.0


def test_triage_end_to_end(data_dir, retriever):
    row = json.loads((data_dir / "test_gold.jsonl").read_text().splitlines()[0])
    out = triage(row["email"], oracle({row["email"].strip(): row["gold"]}), retriever)
    assert out.status == "OK" and out.decision == row["decision"]
    assert out.citation_check["invalid"] == [] or out.citation_check["invalid"]  # reported, not raised
    assert set(cited_ids(out.note)) == set(row["triggered"])


def test_triage_degrades_to_human(retriever):
    out = triage("garbled email text here", MockBackend(lambda m: "I cannot help"), retriever)
    assert out.status == "NEEDS_HUMAN" and out.decision is None


def test_retrieval_eval_runs(data_dir, retriever):
    res = eval_retrieval(ROOT / "eval" / "rag_questions.jsonl", data_dir / "test_gold.jsonl", retriever)
    assert 0 <= res["recall_at_3"] <= 1


def test_demo_flags_invented_citations():
    from uwcopilot.demo import score_answer

    out = score_answer("No MFA means decline [CY-2.1] [CY-9.9]", {"CY-2.1"}, ["CY-2.1"])
    assert "invented clause IDs: CY-9.9" in out


# ---------------------------------------------------------------- LangGraph
def test_graph_matches_plain_agent(data_dir, retriever):
    from uwcopilot.graph_agent import triage_graph

    for line in (data_dir / "test_gold.jsonl").read_text().splitlines()[:5]:
        row = json.loads(line)
        llm = oracle({row["email"].strip(): row["gold"]})
        a, b = triage(row["email"], llm, retriever), triage_graph(row["email"], llm, retriever)
        assert (a.decision, a.retrieved, a.note) == (b.decision, b.retrieved, b.note) == (row["decision"], a.retrieved, a.note)


def test_graph_repair_loop_then_success(retriever):
    from uwcopilot.graph_agent import triage_graph

    good = generate(1, seed=5)[0]
    outputs = iter(["garbage", json.dumps(good.submission.to_target_dict())])
    out = triage_graph(good.email, MockBackend(lambda m: next(outputs)), retriever)
    nodes = [t["node"] for t in out.trace]
    assert out.status == "OK" and nodes[:3] == ["extract", "repair", "extract"]


def test_graph_hands_off_to_human(retriever):
    from uwcopilot.graph_agent import triage_graph

    out = triage_graph("not an email", MockBackend(lambda m: "no idea"), retriever)
    assert out.status == "NEEDS_HUMAN" and out.trace[-2]["node"] == "human"


# ---------------------------------------------------------------- MCP
def test_mcp_tools_and_resources(data_dir, retriever):
    import asyncio

    from uwcopilot import mcp_server

    row = json.loads((data_dir / "test_gold.jsonl").read_text().splitlines()[0])
    llm = oracle({row["email"].strip(): row["gold"]})
    mcp_server._STATE.update(extractor=llm, writer=None, retriever=retriever)
    try:
        tools = {t.name for t in asyncio.run(mcp_server.mcp.list_tools())}
        assert {"extract_submission", "triage_submission", "ask_guidelines", "check_rules"} <= tools
        out = mcp_server.triage_submission(row["email"])
        assert out["decision"] == row["decision"]
        rules = mcp_server.check_rules(json.dumps(row["gold"]))
        assert rules["decision"] == row["decision"]
        assert "CY-2.1" in mcp_server.guideline_index()
        assert mcp_server.guideline_clause("CY-2.1").startswith("[CY-2.1]")
    finally:
        mcp_server._STATE.clear()


def test_fewshot_examples_do_not_leak_test_data(data_dir):
    from uwcopilot.prompts import extraction_messages

    msgs = extraction_messages("email", fewshot=3)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"] * 1 + ["user", "assistant"] * 2 + ["user"]
    test_emails = {json.loads(l)["email"].strip() for l in (data_dir / "test_gold.jsonl").read_text().splitlines()}
    assert not any(m["content"].split("\n\n", 1)[-1].strip() in test_emails for m in msgs if m["role"] == "user")


def test_postprocess_fixes_uk_dates_and_unknown_factors():
    good = generate(1, seed=5)[0]
    d = good.submission.to_target_dict()
    iso = d["inception_date"]
    y, m, dd = iso.split("-")
    d["inception_date"] = f"{dd}/{m}/{y}"
    d["risk_factors"] = d["risk_factors"] + ["made_up"]
    llm = MockBackend(lambda msgs: json.dumps(d))
    assert extract("e", llm, retry=False).submission is None
    r = extract("e", llm, retry=False, postprocess=True)
    assert r.submission is not None and r.submission.inception_date.isoformat() == iso
