"""Streamlit UI for the PDF & Study-Notes Question-Answering Assistant."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    RAGConfig,
    SourceReference,
    StudyNotesRAG,
)

load_dotenv()

SUPPORTED_EXTENSIONS = ["pdf", "txt", "md"]


def init_session_state() -> None:
    """Initialize Streamlit session keys used across reruns."""
    if "rag" not in st.session_state:
        st.session_state.rag = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index_summary" not in st.session_state:
        st.session_state.index_summary = None


def save_uploaded_files(uploaded_files: Iterable, target_dir: Path) -> list[Path]:
    """Write uploaded Streamlit files to a temporary directory and return their paths."""
    saved_paths: list[Path] = []
    for uploaded in uploaded_files:
        safe_name = Path(uploaded.name).name
        dest = target_dir / safe_name
        dest.write_bytes(uploaded.getbuffer())
        saved_paths.append(dest)
    return saved_paths


def build_rag_config(
    api_key: str,
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
) -> RAGConfig:
    """Create a RAGConfig instance from sidebar controls and environment defaults."""
    return RAGConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        llm_model=os.getenv("GEMINI_MODEL", DEFAULT_LLM_MODEL),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        api_key=api_key.strip() or None,
    )


def render_sources(sources: list[SourceReference]) -> None:
    """Display retrieved source passages in a collapsible section."""
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})"):
        for idx, src in enumerate(sources, start=1):
            location = (
                f"{src.source} — Page {src.page}"
                if src.page is not None
                else src.source
            )
            st.markdown(f"**{idx}. {location}**")
            st.caption(src.excerpt)


def render_sidebar() -> None:
    """Render settings, document upload, and FAISS index controls in the sidebar."""
    with st.sidebar:
        st.header("Settings & Notes")

        env_api_key = os.getenv("GOOGLE_API_KEY", "")
        api_key = st.text_input(
            "Google API Key",
            value=env_api_key,
            type="password",
            help="Loaded from .env if set. Needed for Gemini embeddings and chat answers.",
        )

        with st.expander("Chunking & Retrieval", expanded=False):
            chunk_size = st.slider("Chunk size (chars)", 300, 2000, 1000, step=100)
            max_overlap = min(500, chunk_size - 50)
            chunk_overlap = st.slider(
                "Chunk overlap (chars)", 0, max_overlap, min(200, max_overlap), step=50
            )
            top_k = st.slider("Retrieved chunks (top-k)", 1, 10, 4)

        uploaded_files = st.file_uploader(
            "Upload PDFs or study notes",
            type=SUPPORTED_EXTENSIONS,
            accept_multiple_files=True,
        )

        config = build_rag_config(
            api_key=api_key,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
        )
        if st.session_state.rag is not None:
            st.session_state.rag.config.top_k = config.top_k
            st.session_state.rag.config.api_key = config.api_key

        if st.button("Process & Index Notes", type="primary", use_container_width=True):
            if not config.api_key:
                st.error("Please provide a Google API key first.")
            elif not uploaded_files:
                st.warning("Upload at least one PDF, TXT, or MD file.")
            else:
                with st.spinner("Extracting text, creating embeddings, and indexing..."):
                    try:
                        st.session_state.rag = None
                        st.session_state.index_summary = None
                        rag = StudyNotesRAG(config)
                        rag.clear_saved_index()
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            paths = save_uploaded_files(uploaded_files, Path(tmp_dir))
                            doc_count, chunk_count = rag.index_files(paths, persist=True)
                        st.session_state.rag = rag
                        st.session_state.index_summary = (
                            f"Indexed {doc_count} document/page(s) into {chunk_count} chunks."
                        )
                        st.success(st.session_state.index_summary)
                    except Exception as exc:
                        st.error(f"Indexing failed: {exc}")

        helper_rag = StudyNotesRAG(config)
        if helper_rag.has_saved_index():
            if st.button("Load Saved Local Index", use_container_width=True):
                if not config.api_key:
                    st.error("Please provide a Google API key to query the saved index.")
                else:
                    try:
                        helper_rag.load_saved_index()
                        st.session_state.rag = helper_rag
                        st.session_state.index_summary = (
                            f"Loaded saved index from '{config.index_dir}'."
                        )
                        st.success(st.session_state.index_summary)
                    except Exception as exc:
                        st.error(f"Could not load saved index: {exc}")

        if st.session_state.index_summary:
            st.info(st.session_state.index_summary)

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def render_chat() -> None:
    """Render the conversation history and handle new user questions."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    question = st.chat_input("Ask a question about your uploaded notes...")
    if not question:
        return

    if st.session_state.rag is None:
        st.warning("Upload and index your notes (or load a saved index) in the sidebar first.")
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching notes and generating answer..."):
            try:
                response = st.session_state.rag.ask(question)
                st.markdown(response.answer)
                render_sources(response.sources)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "sources": response.sources,
                    }
                )
            except AssertionError:
                error_msg = (
                    "The loaded FAISS index appears incompatible with the current "
                    f"embedding model ('{st.session_state.rag.config.embedding_model}'). "
                    "Re-upload and click 'Process & Index Notes' to rebuild the index cleanly."
                )
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg, "sources": []}
                )
            except Exception as exc:
                error_msg = f"Failed to answer question: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg, "sources": []}
                )


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="PDF & Study-Notes QA Assistant",
        page_icon="📚",
        layout="wide",
    )
    init_session_state()

    st.title("PDF & Study-Notes QA Assistant")
    st.caption(
        "Upload PDFs or study notes, build a local FAISS vector index, and ask grounded questions."
    )

    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
