# Agentic RAG System

An Agentic Retrieval-Augmented Generation system that answers complex questions about a set of course documents. Instead of "search once, then answer", an agent first **analyzes and plans** the question, **chooses tools** (document search, summarization, table analysis, calculator), **checks whether the evidence is enough** and searches again with rewritten queries if it isn't, then **answers with sources** and **grades its own answer** before showing it.

![Pipeline](images/1_pipeline.png)

## Standard RAG vs Agentic RAG

| | Standard RAG | This project |
|---|---|---|
| Retrieval | one search with the raw question | the agent plans one or more tool calls per question |
| Multi-part questions | one query has to cover everything | split into sub-questions; a question naming two courses is searched once per course |
| Numbers, dates, counts | the LLM reads them from text | `analyze_data` (pandas) and `calculator` compute them exactly |
| Weak retrieval | answers anyway | evidence check -> rewritten queries -> retrieve again |
| Answer quality | not checked | evaluator checks faithfulness, completeness and citations; one refinement round |
| Safety limits | - | max 6 tool calls, 1 refinement round, sandboxed tools, document text treated as data |

## Results

**Retrieval** (`python -m scripts.eval_retrieval <file>`): the share of answerable questions whose expected answer is contained in the top-k retrieved chunks.

| Question set | Questions | Hit@1 | Hit@3 | Hit@5 |
|---|---|---|---|---|
| Development (`eval_questions.csv`) | 43 | 84% | 100% | 100% |
| Held-out (`holdout_questions.csv`) | 18 | 56% | 89% | 94% |

![Retrieval results](images/2_retrieval_results.png)

Measured with the offline fallback embedder (TF-IDF + SVD), about 5 ms per query. The default `bge-small-en-v1.5` has not been benchmarked on these sets yet.

- Splitting multi-course questions per course is what lets "Compare X in PY101 and ML301" bring back evidence from both courses instead of the course whose wording happens to match best.
- The one held-out miss is a vocabulary gap ("Who **teaches** PY101 and ML301?" vs "**Instructor**: ..." in the syllabus). A lexical embedder cannot bridge it; a semantic embedder or the agent's query rewrite is meant to.

**Tools** (real outputs on the course data):

```
analyze_data("DA201/schedule.csv", "df[df['deliverable'].str.contains('Quiz')][['week','deliverable','date']]")
   week          deliverable        date
1     2  Notebook 2 + Quiz 1  2026-10-11
3     4  Notebook 4 + Quiz 2  2026-10-25
5     6  Notebook 6 + Quiz 3  2026-11-08

calculator("0.3*72 + 0.4*85 + 0.3*90")          ->  82.6
analyze_data(..., "__import__('os').listdir('.')") ->  Rejected: expression uses a blocked operation.
```

**Agent loop**: `python -m tests.test_agent_offline` runs every branch of the loop with a scripted model (multi-tool plan, query refinement, answer refinement, no-retrieval chit-chat, tool budget stop, planner failure fallback). All pass.

**End-to-end answers**: `python -m scripts.eval_agent holdout_questions.csv` scores the full agent (correct answers, refusals on out-of-scope and wrong-course questions, tool calls and time per question) and writes every answer to a CSV.

## How it works

**Ingestion**

1. **Extract**: one loader per file type. PDF per page, DOCX per heading section, CSV/XLSX per row written as a sentence, TXT/MD whole file. Every piece keeps its course, file and location.
2. **Clean**: lines repeated on most PDF pages (headers/footers) removed, words split across lines re-joined, whitespace collapsed.
3. **Chunk**: line-aware chunks of ~120 words with 20 words of overlap. A `[course - title | file | location]` header is written into each chunk so course codes in a question match in keyword search.
4. **Embed + store**: `BAAI/bge-small-en-v1.5` vectors (with bge's query instruction for questions) in a persistent ChromaDB collection (cosine), plus a BM25 index over the same chunks. `index/manifest.json` records the embedding model, chunk settings and time.

**Agent loop** (`src/agent.py`)

1. **Analyze + plan**: the LLM gets the question, the chat history, the list of courses, files and table columns, and returns JSON: intent, question type, sub-questions and a list of tool calls. Greetings and off-topic chat skip retrieval.
2. **Run tools**: each planned call is executed, up to 6 per question. A failing tool returns an error message instead of crashing the agent; a broken plan falls back to one plain search.
3. **Check evidence**: the LLM judges whether the collected evidence answers every part of the question. If not, it proposes up to 2 new tool calls (usually rewritten, more specific queries) and the agent retrieves again.
4. **Generate**: the answer uses only the evidence, cites every fact as `[file | location]`, says what is missing for partly answerable questions and replies "I couldn't find this in the course documents." when nothing relevant was found.
5. **Evaluate + refine**: a separate LLM call checks faithfulness, completeness and citations. If it fails, the answer is regenerated once with the evaluator's feedback.

**Tools** (`src/tools.py`)

| Tool | Use |
|---|---|
| `search_documents(query, course)` | hybrid search: dense + BM25 merged with Reciprocal Rank Fusion (score = sum of 1/(60 + rank)); a course code in the question filters to that course, two or more codes split the search per course |
| `summarize_document(source, focus)` | summary of one whole file |
| `analyze_data(table, pandas_expression)` | one pandas expression on a schedule table; no builtins except a few safe ones, only `df`/`pd` in scope, blocklist for imports, file access and dunder names |
| `calculator(expression)` | arithmetic through Python's syntax tree, numbers and operators only |

**LLM backends** (`src/llm.py`): `local` runs `Qwen/Qwen2.5-3B-Instruct` with Hugging Face transformers on your GPU or CPU (no API key). `api` uses any OpenAI-compatible endpoint, by default Groq with `openai/gpt-oss-120b`. Both return plain text or parsed JSON.

**App** (`app.py`, Streamlit): chat with the agent, backend and model selection, sources panel (every chunk the answer used, with its fusion score), full agent trace (plan, each tool call and its output, evidence check, self-evaluation), and document upload with index rebuild.

## Files

| File | What it is |
|---|---|
| `app.py` | Streamlit app |
| `src/ingest.py` | loaders, cleaning, chunking, embedding, ChromaDB + chunk store |
| `src/embeddings.py` | bge-small embedder with a TF-IDF + SVD fallback |
| `src/retriever.py` | hybrid retrieval (dense + BM25 + RRF), course filter, multi-course split |
| `src/tools.py` | search, summarize, analyze_data, calculator + the tool descriptions the planner sees |
| `src/agent.py` | the agent loop: plan, tools, evidence check, generate, evaluate, refine |
| `src/llm.py` | local (transformers) and API (OpenAI-compatible) backends, JSON parsing |
| `src/config.py` | all settings, overridable from `.env` |
| `scripts/eval_retrieval.py` | retrieval hit@k per question category |
| `scripts/eval_agent.py` | end-to-end answer accuracy and refusals |
| `scripts/draw_pipeline.py` | draws `images/1_pipeline.png` |
| `scripts/plot_retrieval.py` | runs the retrieval evaluation on both sets and draws `images/2_retrieval_results.png` |
| `tests/test_agent_offline.py` | every branch of the agent loop with a scripted model |
| `make_course_materials.py` | generates the course PDF/DOCX/CSV/TXT files |
| `data/courses/` | 3 courses (PY101, DA201, ML301) x syllabus PDF, lecture notes DOCX, schedule CSV, FAQ TXT |
| `eval_questions.csv`, `holdout_questions.csv` | 57 development and 26 held-out questions with expected answers |

In the question files, `A|B` means the answer must contain A or B, `A&B` means both, and `REFUSE` means the system must refuse.

## Run it

```
pip install -r requirements.txt
copy .env.example .env                       # optional: only needed for the API backend
python -m src.ingest                         # builds index/ from data/courses/
streamlit run app.py                         # opens http://localhost:8501
python -m scripts.eval_retrieval holdout_questions.csv
python -m scripts.eval_agent holdout_questions.csv
python -m tests.test_agent_offline
```

The first run downloads bge-small (~130 MB) and, for the local backend, Qwen2.5-3B-Instruct (~6 GB) from Hugging Face. A GPU is recommended for the local backend. To use a smaller model set `LOCAL_MODEL=Qwen/Qwen2.5-1.5B-Instruct` in `.env`.

To add documents: put PDF/DOCX/CSV/XLSX/TXT/MD files in `data/courses/<FOLDER>/` (or upload them in the app) and rebuild the index.

## Limitations

- The course materials are generated sample data, not a real university's.
- Planning quality depends on the LLM: small local models sometimes return invalid JSON plans (the agent then falls back to a single search) or skip a sub-question.
- Every agentic step is an extra LLM call, so an answer costs 3-5 calls instead of 1. Simple factual questions do not need the full loop.
- `analyze_data` evaluates model-written pandas code in a restricted scope; for untrusted users it should run in an isolated container.

Built as part of the Instant Software Solutions AI & Data Analysis training.
