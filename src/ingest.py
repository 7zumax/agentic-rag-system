"""Processing pipeline: extract -> clean -> chunk -> embed -> store.

    data/courses/<COURSE>/*.pdf|docx|csv|txt|md|xlsx   ->   index/ (ChromaDB + chunks.json)

Run:  python -m src.ingest
"""
import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from . import config
from .embeddings import Embedder

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx"}


# =========================================================== 1. EXTRACT
# Every loader returns a list of {"text", "location"} pieces.
def load_pdf(path):
    from pypdf import PdfReader
    return [{"text": p.extract_text() or "", "location": f"page {i + 1}"}
            for i, p in enumerate(PdfReader(str(path)).pages)]


def load_docx(path):
    """One piece per heading section, so each chunk keeps its section title."""
    from docx import Document
    pieces, title, buf = [], "intro", []
    for para in Document(str(path)).paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if para.style.name.startswith("Heading"):
            if buf:
                pieces.append({"text": "\n".join(buf), "location": title})
            title, buf = text, [text]
        else:
            buf.append(text)
    if buf:
        pieces.append({"text": "\n".join(buf), "location": title})
    return pieces


def load_text(path):
    return [{"text": path.read_text(encoding="utf-8", errors="ignore"), "location": "whole file"}]


def load_table(path):
    """Each row becomes a sentence ("week: 3, topic: Conditions, ...") so search can find it.
    The file itself stays on disk for the analyze_data tool, which computes exact numbers."""
    df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
    return [{"text": ", ".join(f"{c}: {v}" for c, v in row.items()), "location": f"row {i + 1}"}
            for i, row in enumerate(df.astype(str).to_dict("records"))]


LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".txt": load_text, ".md": load_text,
           ".csv": load_table, ".xlsx": load_table}


# =========================================================== 2. CLEAN
def remove_repeated_lines(pieces):
    """Lines that appear on most PDF pages are headers/footers, not content."""
    if len(pieces) < 3:
        return pieces
    counts = Counter(l.strip() for p in pieces for l in set(p["text"].splitlines()) if l.strip())
    repeated = {l for l, n in counts.items() if n >= 0.6 * len(pieces)}
    for p in pieces:
        p["text"] = "\n".join(l for l in p["text"].splitlines() if l.strip() not in repeated)
    return pieces


def clean_text(text):
    text = text.replace(" ", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # re-join words split across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# =========================================================== 3. CHUNK
def chunk_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """Pack whole lines into ~`size`-word chunks; carry the last `overlap` words into the next chunk."""
    chunks, cur = [], []
    for line in (l.strip() for l in text.split("\n")):
        words = line.split()
        while len(words) > size:                       # one very long line: hard split
            if cur:
                chunks.append(" ".join(cur))
                cur = cur[-overlap:]
            chunks.append(" ".join(words[:size]))
            words = words[size - overlap:]
        if cur and len(cur) + len(words) > size:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:]
        cur += words
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def course_titles(data_dir=config.DATA_DIR):
    path = Path(data_dir) / "courses.json"
    return json.loads(path.read_text()) if path.exists() else {}


def build_records(data_dir=config.DATA_DIR, verbose=True):
    data_dir = Path(data_dir)
    titles = course_titles(data_dir)
    records = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED:
            continue
        course = path.parent.name if path.parent != data_dir else "GENERAL"
        rel = path.relative_to(data_dir).as_posix()            # e.g. PY101/schedule.csv
        pieces = LOADERS[path.suffix.lower()](path)
        if path.suffix.lower() == ".pdf":
            pieces = remove_repeated_lines(pieces)
        n0 = len(records)
        for piece in pieces:
            for chunk in chunk_text(clean_text(piece["text"])):
                # the header puts the course code + file into every chunk, so "PY101" in a
                # question matches PY101 chunks in keyword search
                header = f"[{course} - {titles.get(course, course)} | {path.name} | {piece['location']}]"
                records.append({"id": f"c{len(records)}", "text": f"{header}\n{chunk}", "course": course,
                                "source": rel, "location": piece["location"],
                                "doc_type": path.suffix.lower().lstrip(".")})
        if verbose:
            print(f"  {rel:28s} pieces={len(pieces):3d}  chunks={len(records) - n0}")
    return records


# =========================================================== 4+5. EMBED + STORE
def build_index(data_dir=config.DATA_DIR, index_dir=config.INDEX_DIR, verbose=True):
    index_dir = Path(index_dir)
    records = build_records(data_dir, verbose)
    if not records:
        raise ValueError(f"No supported documents found in {data_dir}")
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True)

    embedder = Embedder(index_dir=index_dir)
    texts = [r["text"] for r in records]
    embedder.fit(texts)
    vectors = embedder.embed_docs(texts)

    import chromadb
    col = chromadb.PersistentClient(path=str(index_dir / "chroma")).create_collection(
        "knowledge_base", metadata={"hnsw:space": "cosine"}, embedding_function=None)
    for s in range(0, len(records), 500):
        batch = records[s:s + 500]
        col.add(ids=[r["id"] for r in batch], documents=[r["text"] for r in batch], embeddings=vectors[s:s + 500],
                metadatas=[{k: r[k] for k in ("course", "source", "location", "doc_type")} for r in batch])

    (index_dir / "chunks.json").write_text(json.dumps(records, ensure_ascii=False))
    (index_dir / "manifest.json").write_text(json.dumps({
        "embedding_model": embedder.name, "n_chunks": len(records),
        "chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP,
        "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": sorted({r["source"] for r in records}),
    }, indent=2))
    if verbose:
        print(f"Indexed {len(records)} chunks from {len({r['source'] for r in records})} files with {embedder.name}")
    return len(records)


if __name__ == "__main__":
    build_index()
