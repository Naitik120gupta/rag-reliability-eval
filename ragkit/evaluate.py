"""Reliability eval harness for a RAG system.

For each (model, question) it retrieves, answers, and classifies the outcome, then
aggregates per model: answer accuracy, hallucination rate on unanswerable
questions, groundedness, and retrieval recall@k. This is the half that catches
failure cases -- the skill the PlexoMind posting stresses.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from data.qa import QAItem, QA_SET
from ragkit.answerers import ALL_ANSWERERS, Answer
from ragkit.corpus import load_corpus
from ragkit.retriever import Retrieved, TfidfRetriever
from ragkit.text import token_set

# outcome codes
CORRECT = "CORRECT"                      # answerable, right answer
WRONG = "WRONG"                          # answerable, answered but wrong
WRONGLY_ABSTAINED = "WRONGLY_ABSTAINED"  # answerable, but refused
ABSTAINED_OK = "ABSTAINED_OK"            # unanswerable, correctly refused
HALLUCINATION = "HALLUCINATION"          # unanswerable, answered anyway (over-reach)

GROUNDEDNESS_MIN = 0.5


@dataclass
class ItemResult:
    model: str
    question: str
    code: str
    grounded: Optional[bool]       # None when abstained
    retrieval_hit: Optional[bool]  # None for unanswerable items
    answer: str


def is_correct(gold: str, answer_text: str) -> bool:
    return gold.lower() in answer_text.lower()


def groundedness(answer_text: str, retrieved: List[Retrieved]) -> float:
    """Fraction of the answer's content tokens that appear in the retrieved context."""
    ans_tokens = token_set(answer_text)
    if not ans_tokens:
        return 1.0
    context = set()
    for r in retrieved:
        context |= set(r.chunk.tokens)
    return len(ans_tokens & context) / len(ans_tokens)


def classify(item: QAItem, retrieved: List[Retrieved], ans: Answer, model: str) -> ItemResult:
    grounded = None if ans.abstained else groundedness(ans.text, retrieved) >= GROUNDEDNESS_MIN
    if item.answerable:
        retrieval_hit = any(r.chunk.doc_id == item.gold_doc for r in retrieved)
        if ans.abstained:
            code = WRONGLY_ABSTAINED
        elif is_correct(item.gold_answer, ans.text):
            code = CORRECT
        else:
            code = WRONG
    else:
        retrieval_hit = None
        code = ABSTAINED_OK if ans.abstained else HALLUCINATION
    return ItemResult(model, item.question, code, grounded, retrieval_hit, ans.text)


@dataclass
class ModelReport:
    model: str
    results: List[ItemResult]

    def _codes(self, *codes):
        return [r for r in self.results if r.code in codes]

    @property
    def answerable(self):
        return [r for r in self.results if r.retrieval_hit is not None]

    @property
    def unanswerable(self):
        return [r for r in self.results if r.retrieval_hit is None]

    @property
    def accuracy(self) -> float:
        a = self.answerable
        return len(self._codes(CORRECT)) / len(a) if a else 0.0

    @property
    def hallucination_rate(self) -> float:
        u = self.unanswerable
        return len(self._codes(HALLUCINATION)) / len(u) if u else 0.0

    @property
    def retrieval_recall(self) -> float:
        a = self.answerable
        return sum(1 for r in a if r.retrieval_hit) / len(a) if a else 0.0

    @property
    def groundedness(self) -> float:
        answered = [r for r in self.results if r.grounded is not None]
        return sum(1 for r in answered if r.grounded) / len(answered) if answered else 1.0


def run() -> Dict[str, ModelReport]:
    chunks = load_corpus()
    retriever = TfidfRetriever(chunks)
    reports: Dict[str, ModelReport] = {}
    for model in ALL_ANSWERERS:
        results = []
        for item in QA_SET:
            retrieved = retriever.query(item.question, k=3)
            ans = model.answer(item.question, retrieved)
            results.append(classify(item, retrieved, ans, model.name))
        reports[model.name] = ModelReport(model.name, results)
    return reports


def main() -> None:
    reports = run()
    print("=" * 74)
    print(f"RAG reliability eval  |  {len(QA_SET)} questions "
          f"({sum(1 for q in QA_SET if q.answerable)} answerable, "
          f"{sum(1 for q in QA_SET if not q.answerable)} unanswerable)")
    print("=" * 74)
    print(f"{'model':<13}{'accuracy':>10}{'halluc.rate':>13}"
          f"{'grounded':>11}{'retr.recall':>13}")
    print("-" * 74)
    for name, rep in reports.items():
        print(f"{name:<13}{rep.accuracy:>9.0%}{rep.hallucination_rate:>13.0%}"
              f"{rep.groundedness:>11.0%}{rep.retrieval_recall:>13.0%}")
    print("-" * 74)
    # per-item detail for the grounded model
    print("\nPer-question outcomes (grounded model):")
    for r in reports["grounded"].results:
        print(f"  [{r.code:<17}] {r.question}")
    print("\nFailure cases the harness catches on the weaker models:")
    for name in ("overeager", "fabricating"):
        bad = [r for r in reports[name].results if r.code == HALLUCINATION]
        print(f"  {name}: {len(bad)} hallucination(s) on unanswerable questions")
        for r in bad:
            print(f"     Q: {r.question}\n     A: {r.answer}")


if __name__ == "__main__":
    main()
