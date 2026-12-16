# PDF & Study-Notes Question-Answering Assistant (RAG Pipeline)

A modular Retrieval-Augmented Generation (RAG) application built with **Python**, **LangChain**, **PyPDF**, **FAISS**, **Google Gemini**, and **Streamlit**. Upload PDF textbooks, lecture slides, or Markdown/text study notes, build a local FAISS vector index, and ask questions grounded strictly in your uploaded material with verifiable file and page citations.

**Author:** C. Bharath  
**Repository:** [https://github.com/Bharath25416/pdf-notes-rag-assistant](https://github.com/Bharath25416/pdf-notes-rag-assistant)

---

## Why Grounding and Citations Matter

General-purpose LLMs can sound confident even when guessing or blending outside knowledge with your coursework. For study notes and technical PDFs, ungrounded answers are hard to trust and harder to verify:

- **Strict Context Grounding:** The system prompt (`RAG_PROMPT` in `rag_pipeline.py`) instructs the model to answer **only** using retrieved excerpts from the uploaded notes and to explicitly state when the notes do not contain enough information rather than guessing.
- **Verifiable Page Citations:** `PyPDFLoader` metadata is normalized to **1-based page numbers**, injected into the prompt context (`[<source>, Page <page>]`), and surfaced directly under each assistant response in an expandable `Sources (k)` panel showing the exact source filename, page number, and chunk text.
- **Inspectable Retrieval:** Because retrieval and generation are wired explicitly via LangChain Expression Language (LCEL), every answer is paired with the exact top-$k$ `SourceReference` passages retrieved from FAISS.

---

## Architecture

```text
  +---------------------------+
  |   Streamlit UI (app.py)   |
  |  Upload .pdf / .txt / .md |
  +-------------+-------------+
                |
                v
  +---------------------------+
  |     Document Loaders      |
  |  PyPDFLoader (pypdf) ->   |
  |  1-based page metadata    |
  |  + UTF-8 .txt/.md loader  |
  +-------------+-------------+
                |
                v
  +---------------------------+
  |   Text Chunking           |
  | RecursiveCharacterText    |
  | Splitter (1000 / 200)     |
  +-------------+-------------+
                |
                v
  +---------------------------+       +----------------------------+
  |   Embedding & Indexing    | ----> |  Local FAISS Vector Store  |
  |  GoogleGenerativeAI       |       |  (faiss_index/index.faiss  |
  |  Embeddings               |       |   & index.pkl)             |
  |  (gemini-embedding-001)   |       +-------------+--------------+
  +---------------------------+                     |
                                                    | top-k similarity search
                                                    v
  +---------------------------+       +----------------------------+
  |   Streamlit Chat &        | <---- |  Grounded Generation       |
  |   Collapsible Page        |       |  RAG_PROMPT |              |
  |   Citations (Sources)     |       |  ChatGoogleGenerativeAI    |
  +---------------------------+       |  (gemini-3.5-flash-lite)   |
                                      |  | StrOutputParser()       |
                                      +----------------------------+
```

---

## Key Features & Engineering Decisions

- **Clean Separation of UI and Pipeline (`app.py` vs. `rag_pipeline.py`):**  
  `rag_pipeline.py` encapsulates configuration (`RAGConfig`), structured outputs (`SourceReference`, `RAGResponse`), stage functions (`load_documents`, `split_documents`, `build_vector_store`, `load_vector_store`, `answer_question`), and the `StudyNotesRAG` coordinator class. `app.py` handles only Streamlit session state, sidebar controls, temporary upload storage, and chat rendering.
- **Explicit LCEL Pipeline Over Legacy Chains:**  
  Uses `vector_store.as_retriever(search_kwargs={"k": top_k})` followed by `RAG_PROMPT | llm | StrOutputParser()`. This keeps the retrieval step transparent and returns the exact retrieved `Document` chunks alongside the generated answer for UI citation rendering.
- **Normalized 1-Based PDF Page Citations:**  
  `PyPDFLoader` emits 0-based page indices; `_load_pdf` skips blank/whitespace-only pages and converts `page` to 1-based integers (`int(raw_page) + 1`) so citations align with PDF viewers.
- **Clean Local FAISS Index Lifecycle:**  
  Clicking **Process & Index Notes** clears any stale in-memory session state and invokes `rag.clear_saved_index()` (`clear_vector_store`) before indexing, and `build_vector_store` recreates the target directory (`_recreate_dir`) before saving `index.faiss` and `index.pkl`. Existing saved indexes can also be reloaded across restarts via **Load Saved Local Index**.
- **Guardrails for Configuration & Runtime Errors:**  
  - Uploaded filenames are sanitized with `Path(uploaded.name).name` inside a `tempfile.TemporaryDirectory()` context so raw uploads are not left on disk.
  - The sidebar dynamically caps `chunk_overlap` at `min(500, chunk_size - 50)` to prevent invalid splitter configurations, and syncs live `top_k` and `api_key` updates into `st.session_state.rag.config` across Streamlit reruns.
  - `render_chat` catches `AssertionError` from FAISS vector dimension mismatches (for example, if an older index was created with a different embedding model) and guides the user to rebuild the index cleanly.
- **Secret Hygiene:**  
  `.gitignore` excludes `.env`, `.env.*` (except `.env.example`), `.venv/`, `__pycache__/`, and local FAISS index artifacts (`faiss_index/`, `*.faiss`, `*.pkl`).

---

## Tech Stack

| Layer | Technology | Role in Project |
| :--- | :--- | :--- |
| **Language** | Python | Core application and pipeline logic |
| **Web UI** | Streamlit (`streamlit>=1.38.0`) | Sidebar controls, file uploader, chat interface, source expanders |
| **Orchestration** | LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`) | Document loaders, text splitting, LCEL prompt chain, vector store wrapper |
| **PDF Parsing** | PyPDF (`pypdf>=5.0.0`) | Page-by-page PDF text extraction via `PyPDFLoader` |
| **Vector Store** | FAISS (`faiss-cpu>=1.8.0`) | Local similarity search and disk persistence (`index.faiss`, `index.pkl`) |
| **LLM & Embeddings** | Google Gemini via `langchain-google-genai>=2.0.0` | `gemini-3.5-flash-lite` (`ChatGoogleGenerativeAI`, `temperature=0.2`) & `gemini-embedding-001` (`GoogleGenerativeAIEmbeddings`) |
| **Config Management** | `python-dotenv>=1.0.1` | Loads `GOOGLE_API_KEY` and optional model/index overrides from `.env` |

---

## Project Structure

```text
pdf-notes-rag-assistant/
├── app.py               # Streamlit UI, sidebar controls, chat loop, and source citations
├── rag_pipeline.py      # Modular RAG pipeline, FAISS persistence, and StudyNotesRAG facade
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template (safe to commit)
├── .gitignore           # Excludes .env, .venv/, __pycache__/, and local FAISS indexes
└── README.md            # Project documentation
```

*(Runtime-generated directories/files such as `.venv/`, `.env`, and `faiss_index/` are ignored by `.gitignore`.)*

---

## Local Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/Bharath25416/pdf-notes-rag-assistant.git
cd pdf-notes-rag-assistant
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and add your Google API key (never commit `.env`):

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Edit `.env`:

```env
GOOGLE_API_KEY=your-google-api-key-here

# Optional model and storage settings
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
FAISS_INDEX_DIR=faiss_index
```

*(You can also enter or override the `Google API Key` at runtime in the Streamlit sidebar password field.)*

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

### 6. Index notes and ask questions

1. Open the local Streamlit URL printed in your terminal.
2. Upload one or more `.pdf`, `.txt`, or `.md` study files in the sidebar.
3. Optionally adjust **Chunk size** (`300–2000`, default `1000`), **Chunk overlap** (default `200`), and **Retrieved chunks (top-k)** (`1–10`, default `4`).
4. Click **Process & Index Notes** to extract text, generate `gemini-embedding-001` vectors, and save a clean local FAISS index to `faiss_index/`.
5. Ask questions in the chat input and inspect the **Sources (k)** expander beneath each answer to verify the source file, page number, and retrieved excerpt.

---

## Verification: Grounded Answers & Out-of-Scope Handling

After launching the app with your study PDFs indexed, verify both core RAG behaviors:

1. **Grounded In-Module Answers (With Page Citations):**
   - Ask a specific question covered inside your uploaded PDF or study notes (e.g., a definition, formula, or concept from a specific lecture page).
   - Confirm the assistant answers directly from the document content, cites the file and page number, and displays matching excerpts in the **Sources (`top_k`)** dropdown.
   - Verify the cited page number matches the actual page in the PDF (backed by 1-based normalization in `_load_pdf`).

2. **Out-of-Module Handling (Refusal Instead of Hallucination):**
   - Ask a question unrelated to your uploaded notes (e.g., a topic from a different subject or an arbitrary real-world fact absent from the PDF).
   - Confirm that `RAG_PROMPT` constrains `gemini-3.5-flash-lite` to state that it could not find the answer in the uploaded notes rather than fabricating a response from general pretraining knowledge.
   - If no passages are retrieved at all, `answer_question` returns `"I could not find any relevant passages in the indexed notes."` with an empty sources list.

---

## Future Enhancements

- **Source & Page Filtering:** Filter FAISS retrieval by specific uploaded filenames or page ranges when querying multi-document study packs.
- **Hybrid Retrieval:** Combine dense FAISS similarity search with sparse keyword matching (e.g., BM25) to improve recall on exact formulas, acronyms, and symbol names.
- **OCR Support for Scanned PDFs:** Integrate an OCR fallback for image-only PDFs where `PyPDFLoader` extracts empty text.
- **Streaming Responses:** Stream tokens from `ChatGoogleGenerativeAI` into `st.chat_message` for faster perceived latency on longer explanations.
- **Automated Evaluation Suite:** Add unit tests and retrieval/faithfulness evaluations (e.g., `pytest` + golden Q&A pairs) to benchmark chunk sizes and `top_k` values systematically.
