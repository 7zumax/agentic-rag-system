"""End-to-end evaluation of the agent (needs an LLM).

    correct  = expected answer found in the agent's answer ("A|B" = A or B, "A&B" = both)
    REFUSE   = the agent must answer with the not-found sentence (out-of-scope / wrong-course questions)

Run:  python -m scripts.eval_agent holdout_questions.csv            (LLM_BACKEND from .env)
      python -m scripts.eval_agent holdout_questions.csv api        (force the API backend)
Writes <file>_agent_results.csv with every answer, tool call count and time.
"""
import sys
import time
from pathlib import Path

import pandas as pd

from scripts.eval_retrieval import found
from src.agent import NOT_FOUND, AgenticRAG
from src.llm import get_llm
from src.retriever import HybridRetriever


def refused(answer):
    return NOT_FOUND.lower()[:25] in answer.lower() or "couldn't find" in answer.lower()


def evaluate(path, backend=None):
    agent = AgenticRAG(HybridRetriever(), get_llm(backend))
    rows = []
    for q, cat, exp in pd.read_csv(path)[["question", "category", "expected"]].itertuples(index=False):
        t0 = time.time()
        out = agent.run(q)
        ans = out["answer"]
        ok = refused(ans) if exp == "REFUSE" else (found(exp, ans) and not refused(ans))
        rows.append({"question": q, "category": cat, "expected": exp, "correct": ok, "answer": ans,
                     "tool_calls": sum(t["step"] == "tool_call" for t in out["trace"]),
                     "refined": any(t["step"] == "refine" for t in out["trace"]),
                     "seconds": round(time.time() - t0, 1)})
        print(f"{'OK  ' if ok else 'MISS'} {q}")
    res = pd.DataFrame(rows)
    print("\n", (res.groupby("category")["correct"].mean() * 100).round(0).to_string())
    print(f"\nALL: {res['correct'].mean():.0%} correct | avg {res['tool_calls'].mean():.1f} tool calls | "
          f"avg {res['seconds'].mean():.1f} s/question")
    res.to_csv(Path(path).stem + "_agent_results.csv", index=False)
    return res


if __name__ == "__main__":
    evaluate(sys.argv[1] if len(sys.argv) > 1 else "holdout_questions.csv",
             sys.argv[2] if len(sys.argv) > 2 else None)
