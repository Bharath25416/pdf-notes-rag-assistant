"""Modular Retrieval-Augmented Generation (RAG) pipeline for PDFs and study notes.

Pipeline stages:
1. Load: Extract text from PDF files (via PyPDF) and plain-text/Markdown notes.
2. Split: Break documents into overlapping chunks for accurate retrieval.
3. Embed & Index: Convert chunks into vector embeddings and store them in FAISS.
4. Retrieve & Answer: Fetch top-k relevant chunks and generate a grounded answer.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_INDEX_DIR = Path("faiss_index")

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful study assistant. Answer the user's question using ONLY "
            "the provided study-note excerpts below. When citing facts, mention the "
            "source file and page number if available. If the excerpts do not contain "
            "enough information to answer, clearly say you could not find the answer "
            "in the uploaded notes instead of guessing.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


@dataclass(slots=True)
class RAGConfig:
    """Configuration for document chunking, retrieval, and model selection."""

    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4
    llm_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", DEFAULT_LLM_MODEL)
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
    )
    temperature: float = 0.2
    index_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FAISS_INDEX_DIR", str(DEFAULT_INDEX_DIR)))
    )
    api_key: str | None = None


@dataclass(slots=True)
class SourceReference:
    """A retrieved chunk used to ground an assistant response."""

    source: str
    page: int | None
    excerpt: str


@dataclass(slots=True)
class RAGResponse:
    """Structured output returned after answering a question."""

    answer: str
    sources: list[SourceReference] = field(default_factory=list)


def _load_pdf(path: Path) -> list[Document]:
    """Load a PDF file page by page using LangChain's PyPDFLoader."""
    loader = PyPDFLoader(str(path))
    docs = loader.load()

    normalized: list[Document] = []
    for doc in docs:
        text = doc.page_content.strip()
        if not text:
            continue
        raw_page = doc.metadata.get("page")
        page_num = int(raw_page) + 1 if isinstance(raw_page, int) else None
        normalized.append(
            Document(
                page_content=text,
                metadata={"source": path.name, "page": page_num},
            )
        )
    return normalized


def _load_text_note(path: Path) -> list[Document]:
    """Load a plain-text or Markdown study note into a single Document."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [Document(page_content=text, metadata={"source": path.name, "page": None})]


_LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".pdf": _load_pdf,
    ".txt": _load_text_note,
    ".md": _load_text_note,
}


def load_documents(file_paths: Sequence[str | Path]) -> list[Document]:
    """Load PDFs and text/Markdown study notes into LangChain Documents."""
    documents: list[Document] = []
    for raw_path in file_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        loader_fn = _LOADERS.get(path.suffix.lower())
        if loader_fn is None:
            supported = ", ".join(sorted(_LOADERS))
            raise ValueError(
                f"Unsupported file type '{path.suffix}' for {path.name}. "
                f"Supported types: {supported}"
            )
        documents.extend(loader_fn(path))
    return documents


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split loaded documents into overlapping text chunks."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(list(documents))


def create_embeddings(
    api_key: str | None = None,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> GoogleGenerativeAIEmbeddings:
    """Create the embedding model used for indexing and similarity search."""
    kwargs: dict[str, Any] = {"model": model}
    if api_key:
        kwargs["google_api_key"] = api_key
    return GoogleGenerativeAIEmbeddings(**kwargs)


def create_llm(
    api_key: str | None = None,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.2,
) -> ChatGoogleGenerativeAI:
    """Create the chat LLM used to synthesize grounded answers."""
    kwargs: dict[str, Any] = {"model": model, "temperature": temperature}
    if api_key:
        kwargs["google_api_key"] = api_key
    return ChatGoogleGenerativeAI(**kwargs)


def clear_vector_store(index_dir: str | Path) -> None:
    """Remove an existing local FAISS index directory or file if present."""
    path = Path(index_dir)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _recreate_dir(path: Path) -> None:
    """Remove any existing index folder/file and recreate an empty directory."""
    clear_vector_store(path)
    path.mkdir(parents=True, exist_ok=True)


def build_vector_store(
    chunks: Sequence[Document],
    embeddings: Embeddings,
    index_dir: str | Path | None = None,
) -> FAISS:
    """Build a FAISS vector store from document chunks and optionally persist it."""
    if not chunks:
        raise ValueError("Cannot build a FAISS index from an empty chunk list.")

    vector_store = FAISS.from_documents(list(chunks), embeddings)
    if index_dir is not None:
        target_dir = Path(index_dir)
        _recreate_dir(target_dir)
        vector_store.save_local(str(target_dir))
    return vector_store


def load_vector_store(index_dir: str | Path, embeddings: Embeddings) -> FAISS:
    """Load a previously saved local FAISS index from disk."""
    target_dir = Path(index_dir)
    if not (target_dir / "index.faiss").exists():
        raise FileNotFoundError(
            f"No saved FAISS index found in '{target_dir}'."
        )

    # Deserialization uses pickle for docstore metadata; only load trusted local indexes.
    return FAISS.load_local(
        str(target_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def format_context(documents: Sequence[Document]) -> str:
    """Format retrieved chunks with source and page headers for the LLM prompt."""
    formatted_chunks: list[str] = []
    for doc in documents:
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page")
        location = f"{source}, Page {page}" if page is not None else str(source)
        formatted_chunks.append(f"[{location}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted_chunks)


def answer_question(
    vector_store: FAISS,
    question: str,
    llm: BaseChatModel,
    top_k: int = 4,
) -> RAGResponse:
    """Retrieve relevant chunks from FAISS and generate a grounded answer."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(cleaned_question)
    if not retrieved_docs:
        return RAGResponse(
            answer="I could not find any relevant passages in the indexed notes.",
            sources=[],
        )

    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "context": format_context(retrieved_docs),
            "question": cleaned_question,
        }
    )

    sources = [
        SourceReference(
            source=str(doc.metadata.get("source", "Unknown")),
            page=doc.metadata.get("page"),
            excerpt=doc.page_content,
        )
        for doc in retrieved_docs
    ]
    return RAGResponse(answer=answer, sources=sources)


class StudyNotesRAG:
    """High-level coordinator wrapping ingestion, persistence, and Q&A."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.vector_store: FAISS | None = None

    def _embeddings(self) -> GoogleGenerativeAIEmbeddings:
        return create_embeddings(
            api_key=self.config.api_key,
            model=self.config.embedding_model,
        )

    def _llm(self) -> ChatGoogleGenerativeAI:
        return create_llm(
            api_key=self.config.api_key,
            model=self.config.llm_model,
            temperature=self.config.temperature,
        )

    def has_saved_index(self) -> bool:
        """Return True if a persisted FAISS index exists on disk."""
        return (self.config.index_dir / "index.faiss").exists()

    def clear_saved_index(self) -> None:
        """Delete any persisted FAISS index directory from `config.index_dir`."""
        clear_vector_store(self.config.index_dir)

    def index_files(
        self, file_paths: Sequence[str | Path], persist: bool = True
    ) -> tuple[int, int]:
        """Load, split, embed, and index files. Returns (document_count, chunk_count)."""
        documents = load_documents(file_paths)
        if not documents:
            raise ValueError(
                "No readable text was extracted from the provided files."
            )

        chunks = split_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        save_dir = self.config.index_dir if persist else None
        self.vector_store = build_vector_store(
            chunks=chunks,
            embeddings=self._embeddings(),
            index_dir=save_dir,
        )
        return len(documents), len(chunks)

    def load_saved_index(self) -> None:
        """Load an existing FAISS index from `config.index_dir`."""
        self.vector_store = load_vector_store(
            index_dir=self.config.index_dir,
            embeddings=self._embeddings(),
        )

    def ask(self, question: str) -> RAGResponse:
        """Answer a question against the currently loaded FAISS index."""
        if self.vector_store is None:
            raise RuntimeError(
                "No vector index is loaded. Index documents or load a saved index first."
            )
        return answer_question(
            vector_store=self.vector_store,
            question=question,
            llm=self._llm(),
            top_k=self.config.top_k,
        )
