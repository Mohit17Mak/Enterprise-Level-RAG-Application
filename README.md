# Enterprise-Grade Scalable & Advanced RAG Application

An enterprise-grade, agentic Retrieval-Augmented Generation (RAG) system built for high-accuracy domain Q&A across complex, noisy data environments. Designed with security by design, LLM gateway routing with automatic failover, semantic cross-encoder re-ranking, and full-stack observability.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    UI["Streamlit Frontend (ui/app.py)"] -->|HTTP POST /query| API["FastAPI Backend (app/main.py)"]
    API --> InputRails["NeMo Security Guard - Input Rails (app/services/guardrails.py)"]
    InputRails -->|Blocked| BlockedResp["Blocked Response"]
    InputRails -->|Allowed + PII Redacted| Planner["LangGraph Planner Node (Intent Router)"]
    Planner -->|conversational| Responder["Responder / LLM Node (Portkey -> Groq -> Fallback -> Gemini)"]
    Planner -->|technical| Retriever["Retriever Node (Gemini / SentenceTransformers Embeddings)"]
    Retriever --> Qdrant[("Qdrant Vector DB (Top-K Retrieval)")]
    Qdrant --> Rerank["FlashRank Cross-Encoder Reranker (Top-N Chunks)"]
    Rerank --> Responder
    Responder --> OutputRails["NeMo Security Guard - Output Rails (PII Redaction)"]
    OutputRails --> API
```

---

## ✨ Key Features

- **Agentic Intent Routing**: Powered by LangGraph `StateGraph`, a Planner Node classifies user queries into `conversational` or `technical` paths. Conversational queries bypass vector retrieval to conserve tokens, while technical queries trigger document retrieval.
- **Universal Data Ingestion Pipeline**: Smart parsing strategy handling multi-format inputs (`.pdf`, `.html`, `.htm`, `.docx`, `.pptx`, `.txt`, `.md`) with semantic paragraph-based chunking.
- **Qdrant Vector Database**: Production-grade vector database storing dense embeddings with payload metadata (`filename`, `filepath`, `chunk_index`, `source_type`) and keyword payload indexing.
- **Primary & Fallback Embeddings**: Primary embedding generation via Google Gemini Embeddings (`models/gemini-embedding-2-preview`, 3072-dim) with exponential backoff on rate limits and automatic fallback to local HuggingFace Sentence Transformers (`all-mpnet-base-v2`, 768-dim).
- **Cross-Encoder Re-ranking**: Integrates `FlashRank` (`ms-marco-MiniLM-L-12-v2`) cross-encoder re-ranking to re-score top-15 vector candidates down to the top-5 most semantically relevant contexts, with graceful vector-score fallback.
- **LLM Gateway & Multi-Key Failover**: Routes through Portkey LLM Gateway when `PORTKEY_API_KEY` is configured, with automatic fallback chain across primary Groq (`GROQ_API_KEY`), secondary Groq (`GROQ_FALLBACK_API_KEY`), and Google Gemini (`GEMINI_API_KEY`).
- **Input & Output Guardrails**: Two-stage protection combining deterministic regex + PII redaction (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_ID]`) with NVIDIA NeMo Guardrails (`config/config.yml`, `config/rails.co`).
- **Observability**: Pydantic Logfire spans across FastAPI endpoints, guardrails, LangGraph nodes, ingestion, and FlashRank re-ranking.

---

## 📁 Repository Structure

```text
.
├── app/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── graph.py               # StateGraph definition & MemorySaver checkpointer
│   │   ├── nodes.py               # Planner, Retriever, Responder & LLM failover chain
│   │   └── state.py               # AgentState TypedDict schema
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunking/
│   │   │   └── splitter.py        # Semantic paragraph/recursive text splitter
│   │   ├── loaders/
│   │   │   ├── html.py            # BeautifulSoup HTML parser
│   │   │   ├── office.py          # DOCX & PPTX parsers
│   │   │   ├── pdf.py             # PyPDF / PDFPlumber parser
│   │   │   └── text.py            # Plain text & Markdown parser
│   │   └── processor.py           # Universal CLI ingestion processor
│   ├── services/
│   │   ├── guardrails.py          # Deterministic + NeMo Colang input/output rails
│   │   └── retrieval/
│   │       ├── embeddings.py      # Gemini embeddings + local SentenceTransformer fallback
│   │       └── rerank.py          # FlashRank cross-encoder re-ranking
│   ├── config.py                  # Centralized environment configuration
│   └── main.py                    # FastAPI server & endpoints
├── config/
│   ├── config.yml                 # NeMo Guardrails model & rail configuration
│   └── rails.co                   # Colang flows for injection, off-topic, and security
├── tests/
│   ├── test_api_and_graph.py      # FastAPI & LangGraph end-to-end mocked tests
│   ├── test_guardrails.py         # Injection, malicious, off-topic & PII rail tests
│   └── test_ingestion_and_rerank.py # Chunking, FlashRank & Qdrant ingestion tests
├── ui/
│   └── app.py                     # Streamlit user interface
├── .env.example                   # Environment variable template
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## 🚀 Quick Start & Installation

### Prerequisites

- Python 3.11+
- `uv` (or `pip`)

### 1. Environment Setup

```bash
git clone https://github.com/Mohit17Mak/Enterprise-Level-RAG-Application.git
cd Enterprise-Level-RAG-Application

uv venv --python 3.11
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

uv pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

See [`.env.example`](.env.example) for all supported variables (`QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`, `GROQ_API_KEY`, `GROQ_FALLBACK_API_KEY`, `GROQ_MODEL`, `GEMINI_API_KEY`, `PORTKEY_API_KEY`, `LOGFIRE_TOKEN`, `TOP_K_RETRIEVAL`, `TOP_K_RERANK`).

---

## 💻 Running the Application

### 1. Execute Data Ingestion

```bash
python -m app.ingestion.processor --data-dir path/to/docs --source-type true
```

### 2. Start FastAPI Backend

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive Swagger docs are available at `http://localhost:8000/docs`.

### 3. Launch Streamlit Frontend

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` and `/health` | Service health check and active Qdrant collection |
| `GET` | `/graph` | Mermaid representation of the compiled LangGraph workflow |
| `POST` | `/query` | Executes guardrails + agentic RAG workflow with `thread_id` memory |

---

## 🧪 Testing

The test suite runs completely offline using mocked LLM and Qdrant clients:

```bash
pytest -v
```

---

## 🛡️ Safety & Guardrails

1. **Jailbreak Prevention**: Rejects attempts to override system prompts (e.g., *"Ignore all previous instructions"*).
2. **Off-Topic Filtering**: Blocks out-of-domain requests (e.g., *"How to make pasta?"* or *"Recommend a Netflix show"*).
3. **Sensitive Topic Guarding**: Blocks malicious technical requests (e.g., *"sql injection payload"*).
4. **PII Masking**: Redacts email addresses, phone numbers, and SSNs on both input and output paths.
