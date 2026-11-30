"""Retrieval evaluation (no LLM needed).

For every answerable question, find the smallest k for which the top-k retrieved chunks together
contain the expected answer (a two-course question needs evidence from two chunks).
Expected-answer syntax: "A|B" = A or B, "A&B" = A and B. "REFUSE" questions are skipped here
(they test the answering step, not retrieval).

Run:  python -m scripts.eval_retrieval eval_questions.csv
"""
import sys
import time

import pandas as pd

from src.retriever import HybridRetriever


def found(expected, text):
    text = text.lower()
    return any(all(p.strip().lower() in text for p in alt.split("&")) for alt in expected.split("|"))


def evaluate(path="eval_questions.csv", ks=(1, 3, 5)):
    r = HybridRetriever()
    df = pd.read_csv(path)
    df = df[df["expected"] != "REFUSE"].reset_index(drop=True)
    rows, t0 = [], time.time()
    for q, cat, exp in df[["question", "category", "expected"]].itertuples(index=False):
        hits = r.search(q, k=max(ks))
        first = next((i for i in range(1, len(hits) + 1) if found(exp, " ".join(h["text"] for h in hits[:i]))), None)
        rows.append({"question": q, "category": cat, "rank": first,
                     **{f"hit@{k}": first is not None and first <= k for k in ks}})
    res = pd.DataFrame(rows)
    ms = (time.time() - t0) / len(res) * 1000
    print(f"\n{path}: {len(res)} answerable questions | embeddings: {r.embedder.name} | {ms:.0f} ms/query\n")
    summary = res.groupby("category")[[f"hit@{k}" for k in ks]].mean()
    summary.loc["ALL"] = res[[f"hit@{k}" for k in ks]].mean()
    print((summary * 100).round(0).astype(int).astype(str).add("%").to_string())
    misses = res[~res[f"hit@{max(ks)}"]]
    if len(misses):
        print(f"\nNot in top {max(ks)}:")
        for q in misses["question"]:
            print("  -", q)
    return res


if __name__ == "__main__":
    evaluate(sys.argv[1] if len(sys.argv) > 1 else "eval_questions.csv")
