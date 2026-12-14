# QP Analyzer (Question Paper Intelligence Platform)

QP Analyzer is a Flask-based web application powered by **LangChain, LangGraph, FAISS, local Ollama, and hosted Google Gemini** for:
- Analyzing question papers by difficulty, Bloom taxonomy levels, CO/PO outcomes, and Flesch readability indices.
- Generating structural question papers from paragraph text, grounded files, and academic blueprints.
- Running a **Multi-Agent Critique loop** evaluating factuality, duplicate overlap, Bloom alignment, and clarity.
- Switching seamlessly between **local Ollama (default)** and **hosted Google Gemini** through a unified provider abstraction.
- Validating LLM responses with **Pydantic structured JSON schemas** and automatic correction retries.
- Executing **real LangChain tool calling** (`bind_tools`) against FAISS search, curriculum prerequisites, and question analysis tools.
- Comparing multiple papers for overlap, repeated questions, and topic coverage, with CSV and Printable PDF export.

---

## 🏗️ Multi-Provider & Multi-Agent Architecture

### Existing LangGraph Orchestration (Preserved)
```mermaid
graph TD
    User([User Prompt / Files]) --> Intent[Supervisor / Intent Router]
    Intent --> |Tool Query| Tools[LangChain bind_tools Loop]
    Intent --> |Generate| Planner[Assessment Planner Agent]
    Intent --> |Analyze/Upload| OCR[OCR / DOCX / PDF Parser]

    OCR --> Extract[Question Extraction Agent]

    Extract --> Parallel[Parallel Analysis Layer]
    Planner --> Parallel

    subgraph Parallel [8 Parallel Analysis Agents]
        Bloom[Bloom Classifier]
        Diff[Difficulty Evaluator]
        Topic[Topic Classifier]
        Dup[FAISS Duplicate Detector]
        COPO[CO/PO Mapper]
        Marks[Marks/Time Estimator]
        QType[Type Classifier]
        Read[Flesch Readability Scoring]
    end

    Parallel --> RAG[Hybrid RAG Engine]
    RAG --> |FAISS + Curriculum Graph| Gen[Question Generator Agent]
    Gen --> Ans[Answer Generator Agent]
    Ans --> Critique[Multi-Agent Critique Validation]

    Critique --> Score{Quality Score >= 80?}
    Score --> |No & Loop < 3| Gen
    Score --> |Yes| Review[Teacher Approval Review]
    Review --> |Approved| Export[PDF/CSV/Analytics Export]
```

### Multi-Provider LLM Abstraction (`llm_provider.py`)
All LangGraph nodes, RAG generation, structured analysis, and tool-calling agents obtain chat models through a single provider-agnostic interface (`get_chat_model()` / `invoke_with_provider_policy()`):
- **`OllamaProvider` (default)**: Wraps `ChatOllama` (`langchain-ollama`) and preserves automatic model selection (`qwen2.5:7b` -> `qwen2.5:3b` -> `qwen2.5:1.5b`) while honoring `OLLAMA_MODEL` and `OLLAMA_BASE_URL`.
- **`GeminiProvider`**: Wraps `ChatGoogleGenerativeAI` (`langchain-google-genai`) using `GEMINI_API_KEY` and `GEMINI_MODEL`.
- **Typed Error Classification & Secret Redaction**: Maps SDK/transport errors into `MissingAPIKeyError`, `ProviderAuthenticationError`, `ProviderRateLimitError`, `ProviderTimeoutError`, `ProviderNetworkError`, and `StructuredOutputError`, while redacting API keys from logs and HTTP responses.
- **Explicit Opt-In Fallback**: When `LLM_PROVIDER=gemini` fails, QP Analyzer **fails explicitly** by default and never silently pretends a hosted call succeeded. Fallback to Ollama occurs only when `LLM_FALLBACK_TO_OLLAMA=true` and is recorded in logs and `GET /api/llm/status`.

---

## 🛠️ Tech Stack

- **Core**: Python 3.13, Flask, Gunicorn, SQLAlchemy, SQLite, Pydantic v2
- **AI / LLM Orchestration**: LangGraph, LangChain, `langchain-ollama`, `langchain-google-genai`
- **Embeddings & Vector Search**: FAISS (`faiss-cpu`) with `OllamaEmbeddings` (`nomic-embed-text`) locally and `GoogleGenerativeAIEmbeddings` (`gemini-embedding-001`) in cloud mode
- **Data & OCR Processing**: Pandas, PyPDF2, docx XML parsing, Pillow, pytesseract / Tesseract OCR (optional local EasyOCR in `requirements-local-ocr.txt`)
- **Testing**: `pytest`

---

## ⚡ Setup & Configuration

### 1. Set up Python Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Local Ollama Setup (Default Provider)
Install Ollama from [ollama.com](https://ollama.com/) and pull the reasoning and embedding models:
```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

### 3. Hosted Google Gemini API Setup (Optional Hosted Provider)
1. Create an API key in Google AI Studio.
2. Copy `.env.example` to `.env` (never commit `.env` to Git):
   ```powershell
   Copy-Item .env.example .env
   ```
3. Set `LLM_PROVIDER=gemini`, `EMBEDDING_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL`, and `GEMINI_EMBEDDING_MODEL` in `.env`:
   ```env
   LLM_PROVIDER=gemini
   EMBEDDING_PROVIDER=gemini
   GEMINI_API_KEY=your-real-key-in-local-env-only
   GEMINI_MODEL=gemini-2.5-flash
   GEMINI_EMBEDDING_MODEL=gemini-embedding-001
   ```
   > **Note**: Each FAISS index stores `index_meta.json` recording its embedding provider, model, and vector dimension. Incompatible indexes are automatically rebuilt with the active embedding model rather than failing with dimension mismatches.

### 4. Environment Variables Reference (`.env.example`)
| Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | `dev-secret-key` (or random on Render) | Flask session secret key |
| `FLASK_DEBUG` | `false` | Enable Flask debug mode (keep `false` in production) |
| `PORT` | `5000` (or `10000` in Docker) | HTTP listen port |
| `QA_DB_URL` | `sqlite:///qa.db` (`/tmp/qp_analyzer/qa.db` on Render) | SQLAlchemy database URL |
| `USE_LANGCHAIN` | `true` | Enable LangChain / LangGraph pipelines |
| `MAX_UPLOAD_MB` | `10` | Maximum upload payload size in MB |
| `LLM_PROVIDER` | `ollama` | Active LLM provider (`ollama` or `gemini`) |
| `EMBEDDING_PROVIDER` | matches `LLM_PROVIDER` | Active embedding provider (`ollama` or `gemini`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL |
| `OLLAMA_MODEL` | auto (`qwen2.5:7b` priority) | Explicit Ollama chat model name |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Local Ollama embedding model |
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key (required for `gemini`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini chat model name |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Hosted Gemini embedding model |
| `FAISS_INDEX_DIR` | auto by provider/env | Explicit FAISS directory path |
| `LLM_FALLBACK_TO_OLLAMA` | `false` | Opt-in fallback to Ollama if Gemini fails |
| `LLM_TIMEOUT_SECONDS` | `30` | Hosted request timeout in seconds |
| `LLM_MAX_RETRIES` | `2` | Provider/SDK retry count |
| `LLM_TEMPERATURE` | `0.7` | Sampling temperature |

### 5. Switching Providers
Switch between local Ollama and hosted Gemini without changing any application code—just update `LLM_PROVIDER` in `.env` (or process environment) and restart the server, or inspect active status at:
```bash
curl http://localhost:5000/api/llm/status
```

---

## 🧩 Implemented Capabilities & Examples

### 1. Structured JSON Output (`structured_outputs.py`)
LangGraph nodes and the `/api/analyze/structured` endpoint validate LLM outputs against Pydantic v2 schemas (`BloomClassification`, `DifficultyClassification`, `QuestionAnalysisStructured`, `ValidationCritiqueResponse`, `RAGQuestionsResponse`) via `invoke_structured_output()`. If raw JSON is malformed or fails schema validation, `invoke_structured_output()` runs targeted correction retries (up to `max_retries`) before raising `StructuredOutputError`.

**Example Request (`POST /api/analyze/structured`)**:
```bash
curl -X POST http://localhost:5000/api/analyze/structured \
  -H "Content-Type: application/json" \
  -d '{"question": "Compare B-Trees and Hash Indexing for range queries."}'
```

**Sample Validated JSON Response**:
```json
{
  "question_text": "Compare B-Trees and Hash Indexing for range queries.",
  "difficulty": "Medium",
  "difficulty_reasoning": "Requires comparing structural index trade-offs.",
  "bloom": "Analyze",
  "bloom_reasoning": "Learners must compare and differentiate two indexing methods.",
  "subject": "DBMS",
  "topic": "Indexing",
  "subtopic": "B-Trees vs Hashing",
  "keywords": ["B-Tree", "Hashing", "Range Queries"],
  "co_mapping": "CO3",
  "po_mapping": "PO2",
  "marks": 10,
  "estimated_time_minutes": 15,
  "question_type": "Theory",
  "improvement_suggestions": ["Specify workload read/write distribution."]
}
```

### 2. Framework Tool Calling (`agent_tools.py`)
`run_tool_calling_agent()` binds real LangChain `@tool` functions using `llm.bind_tools(tools)` and executes an `AIMessage.tool_calls` -> `BaseTool.invoke()` -> `ToolMessage` loop:
- `search_question_bank`: Searches uploaded documents and questions in FAISS with relevance scores and handles empty retrieval results.
- `get_curriculum_prerequisites`: Queries `CURRICULUM_KNOWLEDGE_GRAPH` via `query_curriculum_graph()`.
- `analyze_question_tool`: Computes heuristic Bloom/difficulty levels, Flesch readability, and FAISS similarity overlap.

When `/api/agent/chat` receives tool-oriented queries (e.g., `"Search uploaded papers for normalization"` or `"What are the prerequisites for trees?"`), the Supervisor routes them through `ask_agent_with_tools()`.

### 3. Hybrid RAG Workflow (Preserved + Cloud Compatible)
1. **Ingestion (`POST /api/rag/upload`)**: Extracts text from PDF, DOCX, TXT, MD, CSV, or images (Tesseract OCR) -> chunks via `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)` -> embeds with `OllamaEmbeddings` locally or `GoogleGenerativeAIEmbeddings` in cloud mode -> persists to FAISS with `index_meta.json` validation.
2. **Retrieval & Grounded Generation (`POST /api/rag/generate`)**: Retrieves top-$k$ chunks from FAISS, filters initialization placeholders, returns a transparent empty state (`retrieval_empty: true`, `questions: []`) if no documents are indexed yet, and generates structured `RAGQuestionsResponse` output when context is present.

---

## ☁️ Render Cloud Deployment

QP Analyzer includes a production `Dockerfile`, `gunicorn.conf.py`, `.dockerignore`, and `render.yaml` Blueprint:
1. Push the repository to GitHub (`origin: https://github.com/Saketh59/questionanalyzer.git`), ensuring `.env` is never committed.
2. In the Render Dashboard, select **New + -> Blueprint** (or **Web Service** with **Docker** runtime) and connect your GitHub repository.
3. Configure secrets in Render Dashboard (**Environment** tab):
   - `GEMINI_API_KEY`: your Google AI Studio API key (never committed to Git or `render.yaml`).
   - `SECRET_KEY`: auto-generated by `render.yaml` (or provide a strong random secret).
   - `LLM_PROVIDER=gemini`, `EMBEDDING_PROVIDER=gemini`, `GEMINI_MODEL=gemini-2.5-flash`, `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`, `FLASK_DEBUG=false`, `RENDER=true`.
4. Render builds the Docker image (`python:3.13-slim` + `tesseract-ocr` + `libgomp1`), runs Gunicorn (`gunicorn -c gunicorn.conf.py app:app`), and verifies `/health`.

> **Persistence Limitation on Render Free Tier**: Free Render web services use an **ephemeral filesystem**. SQLite (`qa.db` under `/tmp/qp_analyzer/qa.db`) and uploaded FAISS indexes reset whenever the container restarts or redeploys. Users can upload PDF/DOCX/TXT/image documents in each session; for durable persistence across restarts, attach a Render Persistent Disk or configure `QA_DB_URL` to a managed PostgreSQL database.

---

## 🧪 Testing & Verification Status

### Implemented & Verified with Automated Tests (`pytest`)
Run the automated test suite (external API calls are mocked):
```powershell
.\venv\Scripts\python.exe -m pytest -v
```
Sample test run output:
```text
============================= test session starts =============================
collected 33 items
tests/test_gemini_live.py::test_live_gemini_structured_output_integration SKIPPED
tests/test_llm_provider.py::test_ollama_provider_default_initialization PASSED
tests/test_llm_provider.py::test_ollama_provider_respects_env_model PASSED
tests/test_llm_provider.py::test_gemini_provider_initialization PASSED
tests/test_llm_provider.py::test_provider_switching_without_code_changes PASSED
tests/test_llm_provider.py::test_missing_gemini_api_key_raises PASSED
...
================= 32 passed, 1 skipped in 12.77s ==================
```

### Optional Live Gemini API Integration Test
`tests/test_gemini_live.py` runs an end-to-end live Gemini API call **only when a valid `GEMINI_API_KEY` is configured** in your environment:
```powershell
$env:GEMINI_API_KEY="your-real-key"
.\venv\Scripts\python.exe -m pytest tests/test_gemini_live.py -v
```
Without `GEMINI_API_KEY` configured, this test is automatically skipped so the suite never requires paid API credentials.

---

## 🚀 Run the Application
```powershell
.\venv\Scripts\python.exe app.py
```
Access the platform at `http://localhost:5000`.
