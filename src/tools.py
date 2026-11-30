"""The agent's tools. Each returns {"output": str, "sources": [...]}.

    search_documents    hybrid search over all documents (optionally one course)
    summarize_document  LLM summary of one whole file
    analyze_data        one pandas expression on a CSV/XLSX table (exact counts, filters, dates)
    calculator          safe arithmetic (grade weights, averages, percentages)
"""
import ast
import math
import operator
from pathlib import Path

import pandas as pd

from . import config


# ------------------------------------------------------------------ 1. search
def search_documents(retriever, query, course=None, k=config.TOP_K):
    hits = retriever.search(query, k=k, course=course)
    sources = [{"label": label(h), "source": h["source"], "location": h["location"], "text": h["text"],
                "rrf_score": h["rrf_score"], "similarity": h["similarity"]} for h in hits]
    text = "\n\n".join(f"[{s['label']}] {s['text']}" for s in sources)
    return {"output": text or "No results.", "sources": sources}


def label(hit):
    return f"{hit['source']} | {hit['location']}"


# ------------------------------------------------------------------ 2. summarize
def summarize_document(retriever, llm, source, focus=""):
    chunks = [c for c in retriever.chunks if c["source"] == source]
    if not chunks:
        return {"output": f"Unknown document '{source}'. Available: {retriever.sources}", "sources": []}
    text = "\n".join(c["text"] for c in chunks)[:8000]
    summary = llm.chat("You summarize documents faithfully, using only the given text, as short bullet points.",
                       f"Summarize '{source}'" + (f", focusing on: {focus}" if focus else "") + f".\n\nTEXT:\n{text}",
                       max_tokens=500)
    return {"output": summary, "sources": [{"label": f"{source} | whole file", "source": source,
                                            "location": "whole file", "text": text[:400] + " ..."}]}


# ------------------------------------------------------------------ 3. data analysis
def list_tables(data_dir=config.DATA_DIR):
    root = Path(data_dir)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix.lower() in {".csv", ".xlsx"})


def load_table(name, data_dir=config.DATA_DIR):
    path = Path(data_dir) / name
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)


def describe_tables(data_dir=config.DATA_DIR):
    out = []
    for t in list_tables(data_dir):
        df = load_table(t, data_dir)
        out.append(f"- {t}: {len(df)} rows, columns {list(df.columns)}; first row {df.iloc[0].to_dict()}")
    return "\n".join(out)


BLOCKED = ("import", "__", "open", "exec", "eval", "os.", "sys.", "subprocess", "to_csv", "to_excel",
           "to_pickle", "read_", "globals", "locals", "getattr", "setattr", "lambda", "compile")


def analyze_data(table, pandas_expression, data_dir=config.DATA_DIR):
    """Evaluate ONE pandas expression on `df`. No builtins except a few safe ones, only `df` and `pd`
    in scope, and a blocklist of dangerous names."""
    if table not in list_tables(data_dir):
        return {"output": f"Unknown table '{table}'. Available: {list_tables(data_dir)}", "sources": []}
    expr = pandas_expression.strip()
    if not expr or "\n" in expr or any(b in expr for b in BLOCKED):
        return {"output": "Rejected: expression uses a blocked operation.", "sources": []}
    df = load_table(table, data_dir)
    safe = {"len": len, "round": round, "sum": sum, "min": min, "max": max, "str": str, "int": int, "float": float}
    try:
        result = eval(expr, {"__builtins__": safe}, {"df": df, "pd": pd})
    except Exception as e:
        return {"output": f"Error: {type(e).__name__}: {e}. Columns: {list(df.columns)}", "sources": []}
    out = result.to_string() if isinstance(result, (pd.DataFrame, pd.Series)) else str(result)
    return {"output": out[:3000], "sources": [{"label": f"{table} | pandas", "source": table, "location": "computed",
                                               "text": f"{expr}\n=> {out[:300]}"}]}


# ------------------------------------------------------------------ 4. calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sqrt": math.sqrt, "round": round, "abs": abs, "min": min, "max": max}


def calculator(expression):
    """Walks the expression's syntax tree and allows only numbers, + - * / ** % // and a few functions."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError("unsupported expression")
    try:
        value = ev(ast.parse(str(expression).replace("^", "**"), mode="eval").body)
        return {"output": f"{expression} = {round(value, 4)}", "sources": []}
    except Exception as e:
        return {"output": f"Calculator error: {e}", "sources": []}


TOOL_SPECS = """
- search_documents(query: str, course: str|null): hybrid semantic + keyword search over all course documents (syllabus PDFs, lecture notes, schedules, FAQs). Set `course` (e.g. "PY101") when the question is about one course.
- summarize_document(source: str, focus: str): summary of one whole file, e.g. source="ML301/syllabus.pdf".
- analyze_data(table: str, pandas_expression: str): ONE pandas expression on `df` (the table). Use for counting, filtering, dates and anything about schedule rows. Example: df[df['deliverable'].str.contains('Quiz')]['week'].tolist()
- calculator(expression: str): exact arithmetic, e.g. 0.3*72 + 0.4*85 + 0.3*90
"""
