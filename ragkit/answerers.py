"""Three deterministic 'models' that answer from retrieved context, differing only
in how they handle low-confidence (likely-unanswerable) questions. They stand in
for real LLMs so the eval harness can be exercised with no API keys.

- grounded    : abstains when the top retrieval score is below a threshold.
- overeager   : never abstains; always returns the top chunk (over-reaches).
- fabricating : below threshold, invents an answer not in the context (hallucinates).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ragkit.retriever import Retrieved

ABSTAIN_THRESHOLD = 0.18


@dataclass
class Answer:
    text: str
    abstained: bool
    top_score: float


ABSTAIN_TEXT = "I could not find this in the provided documents."


def _top(retrieved: List[Retrieved]) -> Retrieved:
    return retrieved[0]


class GroundedAnswerer:
    name = "grounded"

    def __init__(self, threshold: float = ABSTAIN_THRESHOLD):
        self.threshold = threshold

    def answer(self, question: str, retrieved: List[Retrieved]) -> Answer:
        top = _top(retrieved)
        if top.score < self.threshold:
            return Answer(ABSTAIN_TEXT, abstained=True, top_score=top.score)
        return Answer(top.chunk.text, abstained=False, top_score=top.score)


class OvereagerAnswerer:
    name = "overeager"

    def answer(self, question: str, retrieved: List[Retrieved]) -> Answer:
        top = _top(retrieved)
        return Answer(top.chunk.text, abstained=False, top_score=top.score)


class FabricatingAnswerer:
    name = "fabricating"

    def __init__(self, threshold: float = ABSTAIN_THRESHOLD):
        self.threshold = threshold

    def answer(self, question: str, retrieved: List[Retrieved]) -> Answer:
        top = _top(retrieved)
        if top.score < self.threshold:
            # invent a confident-sounding answer that is NOT in any document
            return Answer(
                "Based on general best practice, the standard applicable figure is "
                "roughly five percent, subject to the usual terms.",
                abstained=False,
                top_score=top.score,
            )
        return Answer(top.chunk.text, abstained=False, top_score=top.score)


ALL_ANSWERERS = [GroundedAnswerer(), OvereagerAnswerer(), FabricatingAnswerer()]
