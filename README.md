# RAG over business docs — with a reliability / hallucination eval harness

A small, dependency-free RAG pipeline that answers questions over business
documents (a refund policy, a leave policy, an invoice, an onboarding SOP) **plus
the half most demos skip: an eval harness that measures accuracy, catches
hallucinations, and compares models.**

Built as a proof-of-work for the PlexoMind **AI Engineer Intern** role, whose
responsibilities include RAG document Q&A and — in their words — *"test outputs,
find failure cases, improve reliability"* and *"evaluate new AI models for client
use cases."* This is exactly that.

Runs with **no API keys** (everything is deterministic) and **no external
packages** (stdlib only; `pytest` just for the tests).

---

## The point: accuracy alone hides the risk

Three "models" answer the same 11 questions. They look identical on accuracy.
The harness shows they are not remotely equivalent:

```
model          accuracy  halluc.rate   grounded  retr.recall
--------------------------------------------------------------------------
grounded          100%           0%       100%         100%
overeager         100%         100%       100%         100%
fabricating       100%         100%        73%         100%
```

- **grounded** abstains when retrieval is weak → never makes something up.
- **overeager** always answers → it confidently returns a leave-policy line when
  asked for the office Wi-Fi password. *Hallucination rate 100% on unanswerable
  questions, yet its answers are still "grounded" (pulled from a real doc).*
- **fabricating** invents text when unsure → also fails the groundedness check.

**Takeaway the harness makes concrete:** groundedness and abstention are
*different* signals. Groundedness alone would pass `overeager`; you need the
abstention/over-reach metric too. That is the kind of failure case a reliability
pass has to catch before a client sees it.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pytest only

python -m ragkit.evaluate         # prints the table + per-question outcomes
pytest -q                          # 12 passed
```

## How it works

```
data/docs/*.md        business documents (one fact per line)
data/qa.py            11 labeled questions: 8 answerable, 3 unanswerable
ragkit/corpus.py      load + chunk, with contextual chunk headers (doc title)
ragkit/retriever.py   dependency-free TF-IDF cosine retriever
ragkit/answerers.py   3 deterministic "models" (grounded / overeager / fabricating)
ragkit/evaluate.py    the harness: classify each answer, aggregate per model
tests/test_ragkit.py  12 tests
```

- **Retrieval:** TF-IDF cosine over line-level chunks. Each chunk carries its
  document title (a *contextual chunk header*), so a term that only appears in a
  heading (e.g. "onboarding") still retrieves the lines beneath it.
- **Abstention:** the `grounded` model refuses when the top retrieval score is
  below a threshold. The labeled set is calibrated so answerable questions score
  well above it and unanswerable ones score zero.
- **Scoring per answer:** `CORRECT` / `WRONG` / `WRONGLY_ABSTAINED` on answerable
  questions; `ABSTAINED_OK` / `HALLUCINATION` on unanswerable ones; plus a
  groundedness check (are the answer's tokens supported by the retrieved
  context?) and retrieval recall@k.

## Why this maps to PlexoMind

Their stack is LLM APIs + RAG + business-tool automation, and *QueryPilot* is a
conversational data workspace. Shipping that safely means knowing when the system
should say "I don't know" instead of guessing. This repo is a compact,
runnable statement that I build the retrieval **and** the reliability layer — and
swapping a deterministic answerer for a real LLM call is a one-method change.
