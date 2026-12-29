"""Tokenization shared by the retriever, answerers, and groundedness check."""
from __future__ import annotations

import re
from typing import List

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "of", "for", "to", "in", "on", "at", "by", "with",
    "and", "or", "but", "if", "then", "than", "that", "this", "these", "those",
    "i", "you", "we", "they", "it", "my", "our", "your", "their", "how", "what",
    "which", "who", "when", "where", "why", "can", "may", "will", "would",
    "should", "much", "many", "get", "got", "have", "has", "from", "about",
    "as", "per", "any", "all", "each", "there",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def token_set(text: str) -> set:
    return set(tokenize(text))
