"""Labeled QA set over the business docs.

Each item: the question, the expected answer substring (None if the docs do NOT
contain the answer and the system should abstain), and the doc the answer lives in.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class QAItem:
    question: str
    gold_answer: Optional[str]  # None => unanswerable from the corpus (should abstain)
    gold_doc: Optional[str]

    @property
    def answerable(self) -> bool:
        return self.gold_answer is not None


QA_SET: List[QAItem] = [
    # --- answerable --------------------------------------------------------
    QAItem("How many days do I have to request a refund on an annual plan?",
           "30 days", "refund_policy"),
    QAItem("Where are refunds paid back to?",
           "original payment method", "refund_policy"),
    QAItem("How many paid leave days do interns get?",
           "12 days", "employee_leave_policy"),
    QAItem("How much paid annual leave do full-time employees accrue?",
           "18 days", "employee_leave_policy"),
    QAItem("What is the total amount due on invoice INV-1042?",
           "62,540", "invoice_INV-1042"),
    QAItem("What are the payment terms on the invoice?",
           "Net 30", "invoice_INV-1042"),
    QAItem("How far in advance must leave requests be submitted?",
           "3 days", "employee_leave_policy"),
    QAItem("What is step 1 of the client onboarding process?",
           "welcome email", "onboarding_sop"),
    # --- unanswerable (not covered by the corpus -> should abstain) --------
    QAItem("Which programming language is the product built with?",
           None, None),
    QAItem("What is the office Wi-Fi password?",
           None, None),
    QAItem("Who is the current CEO of the company?",
           None, None),
]
