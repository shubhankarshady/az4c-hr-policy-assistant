"""Offline tests for section chunking, hybrid lexical retrieval, and QA validation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from assistant import qa
from assistant.chunker import parse_handbook
from assistant.retrieval import HybridRetriever
from data.generate import make as generate_handbook

PARAPHRASED_CASES: list[tuple[str, str]] = [
    ("How fast does HR respond to portal tickets?", "1.4"),
    ("What is the latest time I can log in before being marked late?", "2.3"),
    ("How long do I have to use a comp-off earned on a weekend?", "2.4"),
    ("What happens to unused CL at year end?", "4.1"),
    ("Can I encash leftover EL when resigning?", "4.2"),
    ("When do I need a doctor's note for sick days?", "4.3"),
    ("How many paid weeks off do new mothers get for their first baby?", "4.4"),
    ("How many days off do fathers get after childbirth?", "4.5"),
    ("How many days of leave are allowed if a grandparent passes away?", "4.6"),
    ("What is the cap on unpaid leave before the HR head must approve?", "4.8"),
    ("Which day of the week must everyone attend the office?", "5.1"),
    ("What is the monthly broadband reimbursement for remote workers?", "5.3"),
    ("Can I work from abroad for a few weeks?", "5.4"),
    ("What is the hotel budget in Mumbai for a G2 employee?", "6.2"),
    ("When should I take a train instead of booking a flight?", "6.4"),
    ("What is the per-km rate if I drive my own car for client visits?", "6.5"),
    ("Within how many days must I file an expense reimbursement?", "7.1"),
    ("What is the per-person budget when dining with clients?", "7.3"),
    ("How much notice does a manager in grade G4 have to serve when quitting?", "8.1"),
    ("When is my F&F payout settled after my last day?", "8.3"),
    ("How much RAM is in a software developer's laptop?", "9.1"),
    ("How many hours do I have to report a stolen company laptop?", "9.3"),
    ("How much health insurance coverage is provided for my parents?", "11.2"),
    ("How much is the referral payout and when is it paid?", "13.3"),
    ("What is the penalty fee for losing an office ID badge?", "19.1"),
]


@pytest.fixture(scope="module")
def generated_handbook(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("handbook_eval")
    return generate_handbook("retrieval-test@example.com", out=out_dir)


@pytest.fixture(scope="module")
def parsed_handbook(generated_handbook: Path):
    return parse_handbook(generated_handbook.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def retriever(parsed_handbook) -> HybridRetriever:
    return HybridRetriever(parsed_handbook)


def test_appendix_a_excluded_and_appendix_b_extracted(parsed_handbook) -> None:
    ids = {sec.section_id for sec in parsed_handbook.sections}
    assert not any(sec_id.startswith("A.") for sec_id in ids)
    assert {"A.1", "A.2", "A.3", "A.4"}.issubset(parsed_handbook.superseded_ids)
    assert "B.1" in ids
    assert parsed_handbook.abbreviations.get("wfh") == "work from home"
    assert parsed_handbook.abbreviations.get("el") == "earned leave"
    assert parsed_handbook.abbreviations.get("lwp") == "leave without pay"


@pytest.mark.parametrize(
    "query",
    [
        "Under the 2023 work from home policy, how many days could I WFH?",
        "What was the 2022 earned leave carry forward rule?",
        "How much was the 2021 mobile phone bill reimbursement?",
        "What was the 2020 notice period for confirmed employees?",
    ],
)
def test_superseded_queries_never_return_appendix_a(retriever: HybridRetriever, query: str) -> None:
    results = retriever.search(query, top_k=5)
    assert all(not r.chunk.section_id.startswith("A.") for r in results)


def test_tables_preserved_intact_within_sections(parsed_handbook) -> None:
    by_id = {sec.section_id: sec for sec in parsed_handbook.sections}

    for sec_id, expected_headers in [
        ("6.2", ("| Grade | Who | Daily allowance | Hotel limit per night |", "G1", "G4")),
        ("8.1", ("| Status | Notice period |", "On probation", "Manager (grade G4)")),
        ("10.1", ("| Date (2026) | Holiday |", "Republic Day", "Independence Day")),
        ("10.2", ("| Date (2026) | Floating holiday |", "Makar Sankranti")),
    ]:
        body = by_id[sec_id].body
        for token in expected_headers:
            assert token in body, f"{token!r} missing from section {sec_id}"
        table_lines = [line for line in body.splitlines() if line.strip().startswith("|")]
        assert len(table_lines) >= 4


@pytest.mark.parametrize("question,expected_section", PARAPHRASED_CASES)
def test_paraphrased_retrieval_top5(retriever: HybridRetriever, question: str, expected_section: str) -> None:
    results = retriever.search(question, top_k=5)
    retrieved_ids = [r.chunk.section_id for r in results]
    assert expected_section in retrieved_ids, (
        f"Expected {expected_section} in top-5 for {question!r}, got {retrieved_ids}"
    )


def test_paraphrased_retrieval_top1_precision(retriever: HybridRetriever) -> None:
    top1_hits = sum(
        1
        for question, expected in PARAPHRASED_CASES
        if (res := retriever.search(question, top_k=1)) and res[0].chunk.section_id == expected
    )
    assert top1_hits >= 21, f"Expected >= 21/25 top-1 hits, got {top1_hits}/25"


def test_two_part_question_prioritizes_first_part(retriever: HybridRetriever) -> None:
    results = retriever.search(
        "What is the home internet allowance and how much can I claim for an office chair?",
        top_k=5,
    )
    retrieved_ids = [r.chunk.section_id for r in results]
    assert "5.3" in retrieved_ids and "5.5" in retrieved_ids
    assert retrieved_ids[0] == "5.3"


def test_qa_fails_closed_when_llm_unavailable(monkeypatch: pytest.MonkeyPatch, generated_handbook: Path) -> None:
    monkeypatch.setenv("HANDBOOK_PATH", str(generated_handbook))

    def _boom(*args, **kwargs):
        raise RuntimeError("No LLM endpoint running")

    monkeypatch.setattr(qa, "chat", _boom)
    res = qa.answer("How many casual leaves do I get?")
    assert res == {"answer": "The handbook does not cover this. Please ask HR.", "section": None}


def test_qa_rejects_unretrieved_or_appendix_a_citations(
    monkeypatch: pytest.MonkeyPatch, generated_handbook: Path
) -> None:
    monkeypatch.setenv("HANDBOOK_PATH", str(generated_handbook))

    monkeypatch.setattr(
        qa,
        "chat",
        lambda *a, **kw: json.dumps(
            {"covered": True, "section": "A.1 Work from home policy 2023", "answer": "Up to 4 days."}
        ),
    )
    assert qa.answer("How many days can I work from home?")["section"] is None

    monkeypatch.setattr(
        qa,
        "chat",
        lambda *a, **kw: json.dumps(
            {"covered": True, "section": "24.3 Old electronics", "answer": "Made up citation."}
        ),
    )
    assert qa.answer("How many casual leaves do I get?")["section"] is None

    monkeypatch.setattr(qa, "chat", lambda *a, **kw: "not valid json at all")
    assert qa.answer("How many casual leaves do I get?")["section"] is None


def test_qa_valid_response_and_mentor_phrase_and_length_cap(
    monkeypatch: pytest.MonkeyPatch, generated_handbook: Path
) -> None:
    monkeypatch.setenv("HANDBOOK_PATH", str(generated_handbook))

    monkeypatch.setattr(
        qa,
        "chat",
        lambda *a, **kw: json.dumps(
            {
                "covered": True,
                "section": "18.4",
                "answer": "After confirmation, you may ask HR for a mentor from another team.",
            }
        ),
    )
    res = qa.answer("How can I get a mentor?")
    assert res["section"] == "18.4 Buddies and mentors"
    assert "ask HR for a mentor" in res["answer"]

    long_text = "Earned leave policy details. " * 60
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *a, **kw: json.dumps(
            {"covered": True, "section": "4.2 Earned leave", "answer": long_text}
        ),
    )
    res_long = qa.answer("How many earned leaves do I get?")
    assert res_long["section"] == "4.2 Earned leave"
    assert len(res_long["answer"]) < 800


def test_dynamic_handbook_reloading_and_zero_overlap_abstention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hb_a = generate_handbook("alpha@example.com", out=tmp_path / "a")
    hb_b = generate_handbook("beta@example.com", out=tmp_path / "b")

    monkeypatch.setenv("HANDBOOK_PATH", str(hb_a))
    called = False

    def _no_call(*args, **kwargs):
        nonlocal called
        called = True
        return "{}"

    monkeypatch.setattr(qa, "chat", _no_call)
    abstain_zero = qa.answer("Helicopter rides to Mars?")
    assert abstain_zero == {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
    assert called is False

    # Even when generic words like "company" or "free" match, a grounded LLM abstains.
    abstain_llm = qa.answer("Does the company provide free helicopter rides to Mars?")
    assert abstain_llm == {"answer": "The handbook does not cover this. Please ask HR.", "section": None}

    # Switch HANDBOOK_PATH dynamically and verify retriever reloads the new handbook text.
    monkeypatch.setenv("HANDBOOK_PATH", str(hb_b))
    text_b = qa.load_handbook()
    assert qa._get_retriever().sections[0].body in text_b
