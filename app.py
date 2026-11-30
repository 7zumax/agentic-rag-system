"""Streamlit app for the Agentic RAG course assistant.   Run:  streamlit run app.py"""
import json
import os

import streamlit as st

from src import config
from src.ingest import SUPPORTED, build_index

st.set_page_config(page_title="Agentic RAG Course Assistant", layout="wide")


@st.cache_resource(show_spinner="Loading the index...")
def get_retriever(_version):
    from src.retriever import HybridRetriever
    return HybridRetriever()


@st.cache_resource(show_spinner="Loading the language model (first time can take a few minutes)...")
def get_llm(backend, api_key, model):
    from src.llm import get_llm as make
    return make(backend, api_key=api_key, model=model) if backend == "api" else make(backend, model=model)


st.session_state.setdefault("index_version", 0)
st.session_state.setdefault("messages", [])

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Model")
    backend = st.radio("LLM backend", ["local", "api"], index=0 if config.LLM_BACKEND == "local" else 1,
                       help="local = Hugging Face model on your GPU/CPU (no key). api = Groq/OpenAI-compatible.")
    if backend == "api":
        api_key = st.text_input("API key", value=config.LLM_API_KEY, type="password")
        model = st.text_input("Model", value=config.API_MODEL)
    else:
        api_key, model = "", st.text_input("Model", value=config.LOCAL_MODEL)
    show_trace = st.toggle("Show agent trace", value=True)

    st.header("Knowledge base")
    course = st.text_input("Folder for uploads (course code)", value="UPLOADED")
    uploads = st.file_uploader("Add documents", accept_multiple_files=True, type=[s.lstrip(".") for s in SUPPORTED])
    if st.button("Save uploads and rebuild index", use_container_width=True):
        folder = config.DATA_DIR / (course.strip() or "UPLOADED")
        folder.mkdir(parents=True, exist_ok=True)
        for f in uploads or []:
            (folder / os.path.basename(f.name)).write_bytes(f.getbuffer())
        with st.spinner("Extracting, cleaning, chunking, embedding..."):
            n = build_index(verbose=False)
        st.session_state.index_version += 1
        st.success(f"Indexed {n} chunks")

    manifest = config.INDEX_DIR / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        st.caption(f"{m['n_chunks']} chunks | {m['embedding_model']} | indexed {m['indexed_at']}")
        with st.expander(f"{len(m['sources'])} files"):
            st.markdown("\n".join(f"- `{s}`" for s in m["sources"]))
    else:
        st.warning("No index yet. Click 'rebuild index'.")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []

# ------------------------------------------------------------------ chat
st.title("Agentic RAG Course Assistant")
st.caption("Plans the question, picks tools (search, summarize, data analysis, calculator), checks the evidence, "
           "answers with sources and grades its own answer.")


def render_details(msg):
    if msg.get("sources"):
        with st.expander(f"Sources ({len(msg['sources'])})"):
            for s in msg["sources"]:
                st.markdown(f"**{s['label']}**" + (f"  (rrf {s['rrf_score']})" if "rrf_score" in s else ""))
                st.caption(s["text"][:500])
    if show_trace and msg.get("trace"):
        with st.expander("Agent trace"):
            ev = msg.get("evaluation") or {}
            if ev:
                st.markdown(f"**Self-check:** score {ev.get('score')}/5, faithful={ev.get('faithful')}, "
                            f"complete={ev.get('complete')}")
            for t in msg["trace"]:
                st.markdown(f"`{t['time']}s` **{t['step']}**")
                st.json({k: v for k, v in t.items() if k not in ("step", "time")}, expanded=False)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_details(msg)

if question := st.chat_input("Ask about the courses, e.g. 'Compare the late policies of PY101 and ML301'"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if backend == "api" and not api_key:
            st.error("Add an API key in the sidebar, or switch to the local backend.")
            st.stop()
        if not (config.INDEX_DIR / "chunks.json").exists():
            st.error("Build the index first (sidebar).")
            st.stop()
        history = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in st.session_state.messages[-7:-1])
        with st.spinner("Planning, retrieving, checking..."):
            try:
                from src.agent import AgenticRAG
                agent = AgenticRAG(get_retriever(st.session_state.index_version), get_llm(backend, api_key, model))
                result = agent.run(question, history)
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")
                st.stop()
        msg = {"role": "assistant", "content": result["answer"], "sources": result["sources"],
               "trace": result["trace"], "evaluation": result["evaluation"]}
        st.markdown(msg["content"])
        render_details(msg)
        st.session_state.messages.append(msg)
