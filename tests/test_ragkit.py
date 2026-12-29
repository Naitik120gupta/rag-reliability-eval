"""Tests for the retriever, answerers, scoring, and the full eval."""
from __future__ import annotations

import pytest

from data.qa import QA_SET
from ragkit.answerers import (
    ABSTAIN_THRESHOLD,
    FabricatingAnswerer,
    GroundedAnswerer,
    OvereagerAnswerer,
)
from ragkit.corpus import load_corpus
from ragkit.evaluate import (
    HALLUCINATION,
    groundedness,
    is_correct,
    run,
)
from ragkit.retriever import TfidfRetriever


@pytest.fixture(scope="module")
def retriever():
    return TfidfRetriever(load_corpus())


# --- corpus ----------------------------------------------------------------

def test_corpus_loads_with_titles():
    chunks = load_corpus()
    assert len(chunks) >= 15
    assert all(c.title for c in chunks)
    # title tokens are included for retrieval (contextual chunk header)
    onboarding = [c for c in chunks if c.doc_id == "onboarding_sop"]
    assert any("onboarding" in c.tokens for c in onboarding)


# --- retriever -------------------------------------------------------------

def test_answerable_questions_retrieve_gold_doc(retriever):
    for item in QA_SET:
        if not item.answerable:
            continue
        hits = retriever.query(item.question, k=3)
        assert any(h.chunk.doc_id == item.gold_doc for h in hits), item.question


def test_unanswerable_questions_score_below_threshold(retriever):
    for item in QA_SET:
        if item.answerable:
            continue
        top = retriever.query(item.question, k=3)[0].score
        assert top < ABSTAIN_THRESHOLD, item.question


def test_answerable_questions_score_above_threshold(retriever):
    for item in QA_SET:
        if not item.answerable:
            continue
        top = retriever.query(item.question, k=3)[0].score
        assert top >= ABSTAIN_THRESHOLD, item.question


# --- answerers -------------------------------------------------------------

def test_grounded_abstains_on_unanswerable(retriever):
    g = GroundedAnswerer()
    q = "What is the office Wi-Fi password?"
    ans = g.answer(q, retriever.query(q, k=3))
    assert ans.abstained


def test_grounded_answers_answerable(retriever):
    g = GroundedAnswerer()
    q = "How many paid leave days do interns get?"
    ans = g.answer(q, retriever.query(q, k=3))
    assert not ans.abstained
    assert "12 days" in ans.text


def test_overeager_never_abstains(retriever):
    o = OvereagerAnswerer()
    q = "What is the office Wi-Fi password?"
    ans = o.answer(q, retriever.query(q, k=3))
    assert not ans.abstained  # this is exactly the over-reach failure mode


def test_fabricating_invents_ungrounded_answer(retriever):
    f = FabricatingAnswerer()
    q = "Who is the current CEO of the company?"
    retrieved = retriever.query(q, k=3)
    ans = f.answer(q, retrieved)
    assert not ans.abstained
    assert groundedness(ans.text, retrieved) < 0.5  # not supported by context


# --- scoring ---------------------------------------------------------------

def test_is_correct_substring_case_insensitive():
    assert is_correct("Net 30", "Payment terms: Net 30.")
    assert not is_correct("Net 30", "Payment terms: Net 45.")


def test_groundedness_extremes(retriever):
    retrieved = retriever.query("interns leave", k=3)
    grounded_text = retrieved[0].chunk.text
    assert groundedness(grounded_text, retrieved) == pytest.approx(1.0)
    assert groundedness("quantum teleportation zebra", retrieved) == 0.0


# --- full eval -------------------------------------------------------------

def test_full_eval_distinguishes_reliability():
    reports = run()
    g, o, f = reports["grounded"], reports["overeager"], reports["fabricating"]

    # all three retrieve + answer the answerable questions equally well
    assert g.accuracy == 1.0 and o.accuracy == 1.0 and f.accuracy == 1.0
    assert g.retrieval_recall == 1.0

    # the reliability gap the harness exists to surface:
    assert g.hallucination_rate == 0.0
    assert o.hallucination_rate == 1.0
    assert f.hallucination_rate == 1.0

    # groundedness catches fabrication but NOT over-reach -> both signals needed
    assert f.groundedness < 1.0
    assert o.groundedness == 1.0


def test_grounded_model_has_no_hallucinations():
    reports = run()
    halluc = [r for r in reports["grounded"].results if r.code == HALLUCINATION]
    assert halluc == []
