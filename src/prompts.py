"""Shared prompt format (used by the Inspect task AND the fine-tuning script, so train/eval match)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SYSTEM = ("You are a legal analyst. You read the facts of a European Court of Human Rights case and "
          "predict how the Court decided on one specific Convention article.")

def user_prompt(rec: dict) -> str:
    return (f"FACTS OF THE CASE:\n{rec['source_text']}\n\n"
            f"QUESTION: The applicant complains of a breach of Article {rec['article']} "
            f"({rec['article_name']}). Did the Court find a violation of this article?\n\n"
            "Answer in exactly this format:\n"
            "DECISION: violation   (or)   DECISION: no_violation\n"
            "REASONING: 2-4 sentences, grounded only in the facts above.")

def gold_answer(rec: dict) -> str:
    """Training target / few-shot demo answer (reasoning = silver rationale, see gen_rationales.py)."""
    return f"DECISION: {rec['decision']}\nREASONING: {rec['silver_reasoning']}"

def load(split: str) -> list[dict]:
    with open(ROOT / "data" / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]

def fewshot_examples(k: int) -> list[dict]:
    """Deterministic: k/2 violation + k/2 no_violation train records, shortest source text first."""
    tr = sorted(load("train"), key=lambda r: len(r["source_text"]))
    out = []
    for d in ["violation", "no_violation"]:
        out += [r for r in tr if r["decision"] == d][: k // 2]
    out.sort(key=lambda r: r["id"])  # interleaved, deterministic
    return out
