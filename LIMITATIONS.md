# Limitations & honest scope

A focused proof-of-work, not a production RAG system. What it does and does not do:

- **Deterministic stand-in "models."** The three answerers are not LLMs — they
  are fixed policies that read the retrieved context, so the demo runs with no API
  keys and gives identical numbers every run. They represent real LLM behavior
  patterns (calibrated abstention vs. over-reach vs. fabrication). Wiring a real
  OpenAI/Anthropic call into `answerers.py` is a one-method change; the harness
  around it is unchanged.

- **Abstention is a retrieval-score threshold.** The `grounded` model refuses when
  the top TF-IDF score is below a threshold. This works cleanly here because the
  unanswerable questions are genuinely off-corpus (they score ~0). It does **not**
  solve the harder case: a question that *sounds* on-topic, retrieves a
  high-scoring but irrelevant chunk, and gets a confident wrong answer. Catching
  those needs claim-level verification (NLI / "is this answer entailed by the
  context?") — the natural next step, out of scope for this demo.

- **Small, synthetic corpus and QA set.** Four short documents and 11 labeled
  questions, hand-written so the labels are unambiguous. Real evaluation needs a
  larger, human-reviewed set drawn from the client's actual documents.

- **TF-IDF retrieval, not embeddings.** Pure lexical matching (plus contextual
  chunk headers). It has no synonym/paraphrase understanding — a production system
  would use vector embeddings + a reranker. TF-IDF was chosen so the repo stays
  dependency-free and fully reproducible.

- **Correctness is substring match.** An answer is "correct" if it contains the
  gold answer string. That is strict and simple; it does not handle paraphrased-
  but-correct answers, which a real harness would score with an LLM judge or
  normalized matching.

- **Groundedness is token overlap.** Supported-ness is approximated by the share
  of answer tokens present in the retrieved context (≥ 0.5). This is a cheap proxy
  for proper entailment checking.
