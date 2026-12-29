"""Load business docs and split them into retrievable line-level chunks.

Each chunk is enriched with its document's title (a "contextual chunk header"),
so a word that only appears in the heading -- e.g. "onboarding" -- still helps
retrieve the lines under it.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import List

from ragkit.text import tokenize

_DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "docs")


@dataclass
class Chunk:
    doc_id: str
    text: str                       # the raw line (what gets shown as the answer)
    title: str = ""                 # the document's H1 heading
    tokens: List[str] = field(default_factory=list)  # title + line tokens, for retrieval


def load_corpus(docs_dir: str = _DOCS_DIR) -> List[Chunk]:
    """One chunk per non-empty, non-heading line (these docs are one fact per line)."""
    chunks: List[Chunk] = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "*.md"))):
        doc_id = os.path.splitext(os.path.basename(path))[0]
        title = ""
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    if not title:
                        title = line.lstrip("# ").strip()
                    continue
                chunks.append(
                    Chunk(
                        doc_id=doc_id,
                        text=line,
                        title=title,
                        tokens=tokenize(f"{title} {line}"),
                    )
                )
    return chunks
