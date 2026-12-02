# ✨ DocuMind AI — Enterprise Retrieval-Augmented Generation (RAG) Document Assistant

**DocuMind AI** is a production-grade, interactive Retrieval-Augmented Generation (RAG) web application engineered with **Python**, **Streamlit**, **LangChain**, **FAISS**, and **Google Gemini (`gemini-3.5-flash-lite` & `gemini-embedding-001`)**.

Designed for high-precision document intelligence, DocuMind enables users to upload single or multiple PDF documents—or launch built-in sample documents in one click—to extract executive summaries, key metrics, and conversational answers backed by verifiable, page-level source citations.

---

## 🚀 Live Demo & Repository

* **Live Web App:** [documind-ai-rag-assistant.streamlit.app](https://documind-ai-rag-assistant.streamlit.app)
* **GitHub Repository:** [github.com/Jeffrin-I/DocuMind-RAG-Assistant](https://github.com/Jeffrin-I/DocuMind-RAG-Assistant)

---

## 🎯 Key Features & Engineering Highlights

### 1. Multi-PDF Semantic Indexing & Deterministic Caching
* **Page-Level Metadata Extraction:** Parses single or multi-file PDF uploads page-by-page using `pypdf`, preserving exact source filenames and page numbers across every chunk.
* **SHA-256 Index Fingerprinting:** Generates a deterministic cryptographic hash of the uploaded file set and chunking parameters (`chunk_size` and `chunk_overlap`), caching serialized **FAISS** vector stores locally so repeated sessions load instantaneously without redundant API calls.

### 2. Grounded Inference & Hallucination Guardrails
* **Strict Context Enforcement:** Prompts `gemini-3.5-flash-lite` to answer strictly from retrieved top-K semantic passages and explicitly decline when information is absent from the source documents.
* **Verifiable Source Citations:** Displays inline citations (`[Source 1, Page 2]`) paired with an interactive **Verify Sources** drawer showing original text excerpts and similarity confidence percentages.

### 3. Production Resilience & Model Fallback Chain
* **Automatic Model Failover:** Prioritizes `gemini-3.5-flash-lite` for ultra-low-latency streaming and automatically falls back across `gemini-3.5-flash` and `gemini-2.5-flash-lite` if an endpoint is throttled or unavailable.
* **Clean Chunk Stream Parser:** Normalizes structured content blocks from `langchain-google-genai` to render crisp, real-time Markdown streaming without raw JSON metadata artifacts.

### 4. Recruiter & User-Friendly Experience
* **Zero-Friction 1-Click Sample Mode:** Includes built-in enterprise SLA and technical architecture PDFs so evaluators can test the full RAG pipeline immediately without uploading local files.
* **Smart Prompt Chips & Adaptive Styles:** Offers one-click quick prompts (*Executive Summary*, *Key Facts & Metrics*, *Action Items*, *Simple Explanation*), four customizable response styles, and one-click `.md` conversation report exports.

---

## 🏗️ System Architecture

    +-----------------------------------------------------------------------------+
    |                         1. DOCUMENT INGESTION LAYER                         |
    |   Multi-PDF Uploader (pypdf)   OR   Built-In Sample Document Repository     |
    +--------------------------------------+--------------------------------------+
                                           |
                                           v
    +-----------------------------------------------------------------------------+
    |                      2. CHUNKING & VECTOR INDEXING LAYER                    |
    |   RecursiveCharacterTextSplitter (1000 chars / 200 overlap + Page Metadata) |
    |                                      |                                      |
    |                                      v                                      |
    |   Google Gemini Embeddings (models/gemini-embedding-001)                    |
    |                                      |                                      |
    |                                      v                                      |
    |   FAISS Vector Store (.faiss_indexes/ with SHA-256 Deterministic Caching)   |
    +--------------------------------------+--------------------------------------+
                                           |
                                           v
    +-----------------------------------------------------------------------------+
    |                    3. SEMANTIC RETRIEVAL & GENERATION LAYER                 |
    |   User Query / Quick Prompt ─▶ Top-K Similarity Search (L2 Distance Score)  |
    |                                      |                                      |
    |                                      v                                      |
    |   Grounded Prompt + Conversation Window ─▶ Gemini 3.5 Flash-Lite Stream     |
    |                                      |                                      |
    |                                      v                                      |
    |   Cited Markdown Response + Expandable Source Passages + .md Export         |
    +-----------------------------------------------------------------------------+

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend & UI** | Streamlit + Custom CSS | Locked Midnight Slate & Indigo-Cyan dark dashboard, KPI cards, and streaming chat UI |
| **LLM & Embeddings** | Google Gemini API (`langchain-google-genai`) | `gemini-embedding-001` for dense vector representations; `gemini-3.5-flash-lite` for grounded generation |
| **RAG Orchestration** | LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`) | Document schema management, recursive text splitting, and prompt orchestration |
| **Vector Database** | FAISS (`faiss-cpu`) | High-speed local similarity search and persistent vector index storage |
| **PDF Parsing** | `pypdf` | Lightweight, pure-Python page-by-page text extraction |
| **Configuration** | `python-dotenv` & Streamlit Secrets | Secure API key resolution across local `.env` and cloud deployments |

---

## 📂 Project Structure

    DocuMind-RAG-Assistant/
    ├── .github/
    │   └── workflows/
    │       └── keep_alive.yml # Scheduled keep-alive ping for Streamlit Cloud
    ├── .streamlit/
    │   └── config.toml        # Enforces Midnight Slate dark theme across all browsers
    ├── app.py                 # Main Streamlit RAG application, UI styling, and Gemini streaming engine
    ├── requirements.txt       # Python dependencies for local and Streamlit Cloud environments
    ├── .gitignore             # Excludes .env, .venv/, .faiss_indexes/, and __pycache__/
    └── README.md              # Project documentation and architecture guide

---

## ⚙️ Local Installation & Setup

### Prerequisites
* Python **3.10+**
* A free **Google Gemini API Key** from [Google AI Studio](https://aistudio.google.com/apikey)

### Step-by-Step Setup

1. **Clone the repository:**

       git clone https://github.com/Jeffrin-I/DocuMind-RAG-Assistant.git
       cd DocuMind-RAG-Assistant

2. **Create and activate a virtual environment:**
   * **Windows (PowerShell / CMD):**

         python -m venv .venv
         .venv\Scripts\activate

   * **macOS / Linux:**

         python3 -m venv .venv
         source .venv/bin/activate

3. **Install dependencies:**

       pip install -r requirements.txt

4. **Configure your API key:**
   Create a `.env` file in the project root directory and add:

       GOOGLE_API_KEY=your_actual_gemini_api_key_here

5. **Launch the application:**

       streamlit run app.py

   Open `http://localhost:8501` in your browser.

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push this repository to your GitHub account.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select your repository (`Jeffrin-I/DocuMind-RAG-Assistant`), branch (`main`), and main file (`app.py`).
4. Navigate to **App Settings → Secrets** and add:

       GOOGLE_API_KEY = "your_actual_gemini_api_key_here"

5. Click **Deploy** to publish your live application.

---

## 👨‍💻 Author

**Jeffrin I** — AI & ML Engineer  
* Portfolio & Web: [jeffrin.com](https://jeffrin.com)  
* GitHub: [@Jeffrin-I](https://github.com/Jeffrin-I)
