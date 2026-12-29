"""A small, dependency-free TF-IDF cosine retriever."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ragkit.corpus import Chunk
from ragkit.text import tokenize


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


class TfidfRetriever:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.idf: Dict[str, float] = {}
        self._vectors: List[Dict[str, float]] = []
        self._norms: List[float] = []
        self._fit()

    def _fit(self) -> None:
        n = len(self.chunks)
        df: Counter = Counter()
        for c in self.chunks:
            for tok in set(c.tokens):
                df[tok] += 1
        self.idf = {tok: math.log((n + 1) / (d + 1)) + 1.0 for tok, d in df.items()}
        for c in self.chunks:
            vec = self._vectorize(c.tokens)
            self._vectors.append(vec)
            self._norms.append(math.sqrt(sum(w * w for w in vec.values())) or 1.0)

    def _vectorize(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        return {tok: cnt * self.idf.get(tok, 0.0) for tok, cnt in tf.items()}

    def query(self, text: str, k: int = 3) -> List[Retrieved]:
        q_tokens = tokenize(text)
        q_vec = self._vectorize(q_tokens)
        q_norm = math.sqrt(sum(w * w for w in q_vec.values())) or 1.0
        scored: List[Tuple[float, int]] = []
        for i, vec in enumerate(self._vectors):
            # dot product over the smaller vector
            small, big = (q_vec, vec) if len(q_vec) <= len(vec) else (vec, q_vec)
            dot = sum(w * big.get(tok, 0.0) for tok, w in small.items())
            cos = dot / (q_norm * self._norms[i])
            scored.append((cos, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [Retrieved(self.chunks[i], score) for score, i in scored[:k]]
