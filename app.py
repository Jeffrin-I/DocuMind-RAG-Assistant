import hashlib
import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

# ---------------------------------------------------------------------------
# 1. Page Configuration & Locked Dark Theme CSS (Midnight Slate + Indigo-Cyan)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI | Document Intelligence",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

INDEX_DIR = ".faiss_indexes"
os.makedirs(INDEX_DIR, exist_ok=True)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        color-scheme: dark;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #F8FAFC;
    }

    /* Main App Canvas */
    .stApp {
        background: radial-gradient(circle at 15% 10%, #162038 0%, #0B1120 45%, #070B14 100%) !important;
        color: #F8FAFC !important;
    }

    /* Transparent Top Header & Hide Deploy Button */
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    .stAppDeployButton {
        display: none !important;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    /* Sidebar Glass Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #090E1A 100%) !important;
        border-right: 1px solid rgba(99, 102, 241, 0.25);
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0;
    }

    /* Force Dark Styling on Native Widgets (Prevents Light Mode Bleed) */
    div[data-testid="stFileUploader"] section {
        background: rgba(15, 23, 42, 0.85) !important;
        border: 1.5px dashed rgba(99, 102, 241, 0.45) !important;
        border-radius: 14px !important;
        color: #E2E8F0 !important;
    }
    div[data-testid="stFileUploader"] section small,
    div[data-testid="stFileUploader"] section span,
    div[data-testid="stFileUploader"] label,
    div[data-testid="stRadio"] label,
    div[data-testid="stSelectbox"] label,
    div[data-testid="stSlider"] label,
    div[data-testid="stNumberInput"] label,
    div[data-testid="stTextInput"] label {
        color: #E2E8F0 !important;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #0F172A !important;
        border-color: rgba(99, 102, 241, 0.35) !important;
        color: #F8FAFC !important;
    }

    /* Bottom Chat Input Bar */
    div[data-testid="stBottom"] > div {
        background: linear-gradient(180deg, rgba(11, 17, 32, 0) 0%, #0B1120 35%) !important;
    }
    div[data-testid="stChatInput"] {
        background-color: #0F172A !important;
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
        border-radius: 14px !important;
    }
    div[data-testid="stChatInput"] textarea {
        color: #F8FAFC !important;
    }

    /* Hero Header Banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.88) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid rgba(99, 102, 241, 0.38);
        box-shadow: 0 12px 32px rgba(2, 6, 23, 0.6);
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.25rem;
        position: relative;
        overflow: hidden;
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        background: linear-gradient(90deg, #F8FAFC 0%, #C7D2FE 55%, #67E8F9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .hero-desc {
        color: #CBD5E1;
        font-size: 0.96rem;
        margin: 0;
        line-height: 1.5;
    }

    /* Custom KPI Stat Cards */
    .stat-card {
        background: rgba(30, 41, 59, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-top: 3px solid #6366F1;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: left;
        box-shadow: 0 4px 16px rgba(2, 6, 23, 0.4);
    }
    .stat-card.cyan { border-top-color: #06B6D4; }
    .stat-card.violet { border-top-color: #8B5CF6; }
    .stat-card.emerald { border-top-color: #10B981; }

    .stat-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .stat-value {
        font-size: 1.15rem;
        font-weight: 700;
        color: #F8FAFC;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Onboarding Step Cards */
    .step-card {
        background: rgba(30, 41, 59, 0.62);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        height: 100%;
    }
    .step-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 8px;
        background: linear-gradient(135deg, #6366F1, #06B6D4);
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.82rem;
        margin-bottom: 0.55rem;
    }
    .step-title {
        font-weight: 700;
        font-size: 0.98rem;
        color: #F1F5F9;
        margin-bottom: 0.3rem;
    }
    .step-text {
        font-size: 0.86rem;
        color: #94A3B8;
        line-height: 1.45;
        margin: 0;
    }

    /* Status Pill */
    .conn-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }

    /* Quick Prompt & Action Buttons */
    div.stButton > button,
    div.stDownloadButton > button {
        background: rgba(30, 41, 59, 0.88) !important;
        color: #E2E8F0 !important;
        border: 1px solid rgba(99, 102, 241, 0.38) !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        font-size: 0.86rem !important;
        padding: 0.52rem 0.75rem !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.32), rgba(6, 182, 212, 0.28)) !important;
        border-color: #38BDF8 !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
    }

    /* Citation Pill inside Expander */
    .source-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.2);
        color: #A5B4FC;
        border: 1px solid rgba(99, 102, 241, 0.42);
        border-radius: 6px;
        padding: 0.15rem 0.55rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }

    /* Chat Message Containers */
    div[data-testid="stChatMessage"] {
        background: rgba(30, 41, 59, 0.58) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 14px !important;
        padding: 0.85rem 1.1rem !important;
        margin-bottom: 0.75rem !important;
        color: #F8FAFC !important;
    }

    /* Expander Styling */
    details {
        background: rgba(15, 23, 42, 0.65) !important;
        border: 1px solid rgba(99, 102, 241, 0.25) !important;
        border-radius: 10px !important;
    }
    details summary {
        color: #E2E8F0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 2. Sample Documents & Model Configuration
# ---------------------------------------------------------------------------
SAMPLE_DOCS = {
    "Cloud SLA & Security Policy (Sample)": [
        Document(
            page_content=(
                "Enterprise Cloud Service Level Agreement (SLA) — Version 4.2.\n"
                "1. Availability Guarantee: Provider guarantees a Monthly Uptime Percentage of at least 99.95% "
                "for all production compute and vector database clusters. Scheduled maintenance windows occur "
                "Sundays between 02:00 UTC and 04:00 UTC with 72 hours prior notice.\n"
                "2. Service Credits: If uptime falls between 99.0% and 99.95%, the customer receives a 10% monthly fee credit. "
                "If uptime falls below 99.0%, the customer receives a 25% monthly fee credit. Credit claims must be "
                "submitted within 15 business days of the incident."
            ),
            metadata={"source": "Enterprise_Cloud_SLA_v4.2.pdf", "page": 1},
        ),
        Document(
            page_content=(
                "3. Data Encryption & Retention: All customer documents and vector embeddings are encrypted at rest "
                "using AES-256 and in transit using TLS 1.3. Customer data is never used to train foundation models. "
                "Upon contract termination, all tenant indexes and backups are permanently purged within 30 calendar days.\n"
                "4. Incident Response: Severity-1 critical outages have a guaranteed initial engineering response time "
                "of 15 minutes 24/7/365, with hourly status updates until full resolution."
            ),
            metadata={"source": "Enterprise_Cloud_SLA_v4.2.pdf", "page": 2},
        ),
    ],
    "DocuMind RAG Technical Spec (Sample)": [
        Document(
            page_content=(
                "DocuMind Retrieval-Augmented Generation (RAG) Technical Architecture.\n"
                "Pipeline Overview: Uploaded PDF documents are parsed page-by-page using pypdf, segmented via "
                "RecursiveCharacterTextSplitter (1000-character windows with 200-character overlap), embedded into "
                "dense vectors using Google Gemini Embeddings (models/gemini-embedding-001), and indexed locally in FAISS.\n"
                "Hallucination Guardrails: During inference, top-k semantic passages are retrieved using L2 similarity "
                "and injected into a strict grounded prompt for Gemini 3.5 Flash-Lite with inline page citations."
            ),
            metadata={"source": "DocuMind_Architecture_Spec.pdf", "page": 1},
        ),
    ],
}

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
]


# ---------------------------------------------------------------------------
# 3. Core Processing & Clean Streaming Helpers
# ---------------------------------------------------------------------------
def resolve_api_key(sidebar_key: str) -> str:
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = st.secrets.get("GOOGLE_API_KEY", "").strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return ""


def compute_fingerprint(uploaded_files, sample_name: str | None) -> str:
    hasher = hashlib.sha256()
    if sample_name:
        hasher.update(f"sample::{sample_name}".encode("utf-8"))
        return hasher.hexdigest()[:16]
    for f in sorted(uploaded_files, key=lambda x: x.name):
        hasher.update(f.name.encode("utf-8"))
        hasher.update(f.getvalue())
    return hasher.hexdigest()[:16]


def extract_uploaded_pdfs(uploaded_files) -> tuple[list[Document], int]:
    documents = []
    total_pages = 0
    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        total_pages += len(reader.pages)
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": uploaded_file.name, "page": page_idx},
                    )
                )
    return documents, total_pages


def get_vectorstore(
    fingerprint: str,
    raw_docs: list[Document],
    api_key: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[FAISS, int, bool]:
    index_path = os.path.join(INDEX_DIR, f"{fingerprint}_{chunk_size}_{chunk_overlap}")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(raw_docs)

    if os.path.exists(index_path):
        vs = FAISS.load_local(
            index_path, embeddings, allow_dangerous_deserialization=True
        )
        return vs, len(chunks), True

    vs = FAISS.from_documents(chunks, embedding=embeddings)
    vs.save_local(index_path)
    return vs, len(chunks), False


def extract_chunk_text(content) -> str:
    """Extract clean plain text from Gemini string or structured block-list chunks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return ""


def stream_grounded_response(
    query: str,
    vectorstore: FAISS,
    chat_history: list[dict],
    api_key: str,
    preferred_model: str,
    top_k: int,
    temperature: float,
    answer_style: str,
):
    results = vectorstore.similarity_search_with_score(query=query, k=top_k)

    context_blocks = []
    sources = []
    for idx, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source", "Document")
        page = doc.metadata.get("page", "?")
        relevance_pct = max(0.0, min(100.0, (1.0 / (1.0 + float(score))) * 100.0))
        context_blocks.append(f"[Source {idx} | {src}, Page {page}]\n{doc.page_content}")
        sources.append(
            {
                "id": idx,
                "source": src,
                "page": page,
                "relevance": relevance_pct,
                "excerpt": doc.page_content,
            }
        )

    context_text = "\n\n---\n\n".join(context_blocks)
    recent_turns = chat_history[-6:]
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recent_turns
    )

    style_guidance = {
        "Balanced & Clear": "Provide a clear, well-structured answer with bullet points where helpful.",
        "Executive Bullet Brief": "Respond using crisp, high-impact bullet points and bold key terms.",
        "Simple & Beginner-Friendly": "Explain in plain, everyday language with zero unnecessary jargon.",
        "Deep Technical Analysis": "Provide a thorough, detailed breakdown covering every nuance in the context.",
    }[answer_style]

    prompt = f"""You are DocuMind AI, an accurate and helpful document assistant.
Answer the user's question strictly using the Retrieved Context below.

Guidelines:
- {style_guidance}
- Cite your sources inline like [Source 1] or [Source 1, Page 2].
- If the answer is not present in the Retrieved Context, say: "I couldn't find that information in the uploaded document(s)." Never guess or invent facts.

Recent Chat History:
{history_text if history_text else "None"}

Retrieved Context:
{context_text}

User Question: {query}
Answer:"""

    models_to_try = [preferred_model] + [
        m for m in MODEL_CANDIDATES if m != preferred_model
    ]

    last_error = None
    for model_name in models_to_try:
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=temperature,
                max_output_tokens=1536,
            )
            iterator = iter(llm.stream(prompt))
            first_chunk = next(iterator)

            def combined_stream():
                first_text = extract_chunk_text(first_chunk.content)
                if first_text:
                    yield first_text
                for chunk in iterator:
                    text_part = extract_chunk_text(chunk.content)
                    if text_part:
                        yield text_part

            return combined_stream(), sources, model_name
        except Exception as err:
            last_error = err
            continue

    raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")


def format_chat_markdown(messages: list[dict], doc_label: str) -> str:
    lines = [f"# DocuMind AI — Conversation Export\n**Document(s):** {doc_label}\n"]
    for m in messages:
        role = "User" if m["role"] == "user" else "DocuMind AI"
        lines.append(f"### {role}\n{m['content']}\n")
    return "\n---\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Sidebar Controls (Zero-Clutter SaaS Layout)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✨ DocuMind AI")
    st.caption("Semantic PDF Intelligence Engine")
    st.markdown('<span class="conn-pill">● Engine Online</span>', unsafe_allow_html=True)

    st.divider()

    if "doc_mode" not in st.session_state:
        st.session_state.doc_mode = "Upload My PDF(s)"

    doc_mode = st.radio(
        "📂 Document Source",
        options=["Upload My PDF(s)", "Try Built-In Sample PDF"],
        key="doc_mode",
    )

    selected_sample = None
    if doc_mode == "Try Built-In Sample PDF":
        selected_sample = st.selectbox(
            "Choose Sample File",
            options=list(SAMPLE_DOCS.keys()),
        )

    st.divider()
    st.markdown("### 🎛️ Response Preferences")
    answer_style = st.selectbox(
        "Answer Format",
        options=[
            "Balanced & Clear",
            "Executive Bullet Brief",
            "Simple & Beginner-Friendly",
            "Deep Technical Analysis",
        ],
        index=0,
    )

    preferred_model = st.selectbox(
        "Gemini Model",
        options=MODEL_CANDIDATES,
        index=0,
        help="Automatically switches to backup models if one is unavailable.",
    )

    with st.expander("⚙️ Advanced RAG Tuning"):
        top_k = st.slider("Passages to Retrieve (Top-K)", 2, 8, 4)
        temperature = st.slider("Temperature", 0.0, 0.7, 0.2, 0.1)
        chunk_size = st.number_input("Chunk Size", 400, 2500, 1000, 100)
        chunk_overlap = st.number_input("Chunk Overlap", 0, 500, 200, 50)
        sidebar_api_key = st.text_input(
            "Custom API Key Override (Optional)",
            type="password",
            placeholder="Uses server key by default",
        )

    st.divider()
    c_clear, c_export = st.columns(2)
    with c_clear:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with c_export:
        if st.session_state.get("messages"):
            st.download_button(
                "📥 Export",
                data=format_chat_markdown(
                    st.session_state.messages,
                    st.session_state.get("doc_label", "Document"),
                ),
                file_name="documind_chat_notes.md",
                mime="text/markdown",
                use_container_width=True,
            )

    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
    st.caption("Crafted with ❤️ by [JEFFRIN I](https://jeffrin-portfolio-dev.vercel.app/)")


# ---------------------------------------------------------------------------
# 5. Main Workspace
# ---------------------------------------------------------------------------
def main():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">RAG • FAISS Vector Search • Gemini 3.5</div>
            <div class="hero-title">DocuMind AI — Chat With Your Documents</div>
            <p class="hero-desc">
                Upload PDFs or launch a 1-click sample file to extract insights, summaries, and exact page-level citations in seconds.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_key = resolve_api_key(sidebar_api_key)
    if not api_key:
        st.info(
            "🔑 **Quick Start:** Add `GOOGLE_API_KEY` to your `.env` file (or Streamlit Secrets), or paste it under **⚙️ Advanced RAG Tuning** in the left sidebar to unlock document indexing."
        )
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_fp" not in st.session_state:
        st.session_state.active_fp = None

    uploaded_files = None
    if doc_mode == "Upload My PDF(s)":
        uploaded_files = st.file_uploader(
            "Drop your PDF document(s) here",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if not uploaded_files:
            s1, s2, s3 = st.columns(3)
            with s1:
                st.markdown(
                    """
                    <div class="step-card">
                        <div class="step-num">1</div>
                        <div class="step-title">Upload Any PDF</div>
                        <p class="step-text">Drop single or multiple PDFs above—reports, resumes, lecture notes, or contracts.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s2:
                st.markdown(
                    """
                    <div class="step-card">
                        <div class="step-num">2</div>
                        <div class="step-title">Semantic Indexing</div>
                        <p class="step-text">Text is chunked and embedded into a cached FAISS vector store for instant retrieval.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s3:
                st.markdown(
                    """
                    <div class="step-card">
                        <div class="step-num">3</div>
                        <div class="step-title">Verified Answers</div>
                        <p class="step-text">Click a quick prompt or ask any question and inspect exact source passages.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
            if st.button("🚀 Don't have a PDF handy? Load Sample Document in 1 Click"):
                st.session_state.doc_mode = "Try Built-In Sample PDF"
                st.rerun()
            return

    fingerprint = compute_fingerprint(uploaded_files, selected_sample)
    if st.session_state.active_fp != fingerprint:
        st.session_state.active_fp = fingerprint
        st.session_state.messages = []

    try:
        if selected_sample:
            raw_docs = SAMPLE_DOCS[selected_sample]
            total_pages = len(raw_docs)
            doc_label = selected_sample
            short_name = selected_sample.split(" (")[0]
        else:
            raw_docs, total_pages = extract_uploaded_pdfs(uploaded_files)
            doc_label = ", ".join(f.name for f in uploaded_files)
            short_name = (
                uploaded_files[0].name
                if len(uploaded_files) == 1
                else f"{len(uploaded_files)} PDFs"
            )

        if not raw_docs:
            st.error("No selectable text found in this PDF. Please upload a text-based PDF.")
            return

        st.session_state.doc_label = doc_label

        with st.spinner("Building semantic vector index..."):
            vectorstore, total_chunks, is_cached = get_vectorstore(
                fingerprint=fingerprint,
                raw_docs=raw_docs,
                api_key=api_key,
                chunk_size=int(chunk_size),
                chunk_overlap=int(chunk_overlap),
            )
    except Exception as exc:
        st.error(f"Could not process document: {exc}")
        return

    # Styled 4-Card KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""<div class="stat-card">
                <div class="stat-label">Active File</div>
                <div class="stat-value" title="{doc_label}">{short_name}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""<div class="stat-card cyan">
                <div class="stat-label">Pages Indexed</div>
                <div class="stat-value">{total_pages} Page{"s" if total_pages != 1 else ""}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="stat-card violet">
                <div class="stat-label">Knowledge Chunks</div>
                <div class="stat-value">{total_chunks} Chunks</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k4:
        badge_text = "Cached ⚡" if is_cached else "Indexed ✨"
        st.markdown(
            f"""<div class="stat-card emerald">
                <div class="stat-label">Vector Engine</div>
                <div class="stat-value">{badge_text}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

    # 1-Click Smart Prompt Bar
    st.markdown("**✨ Quick Prompts (Click to Ask)**")
    q_cols = st.columns(4)
    quick_prompts = [
        ("📋 Executive Summary", "Give me a clear executive summary of what this document is about."),
        ("🎯 Key Facts & Metrics", "What are the most important facts, rules, scores, or numbers in this document?"),
        ("⚡ Action Items", "List any deadlines, requirements, or next steps mentioned."),
        ("💡 Simple Explanation", "Explain the main topic of this document in simple, everyday words."),
    ]
    triggered_prompt = None
    for idx, (label, prompt_text) in enumerate(quick_prompts):
        if q_cols[idx].button(label, use_container_width=True):
            triggered_prompt = prompt_text

    st.divider()

    # Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "✨"):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📚 Verify Sources ({len(msg['sources'])} passages retrieved)"):
                    for s in msg["sources"]:
                        st.markdown(
                            f'<span class="source-badge">Source {s["id"]} • {s["source"]} • Page {s["page"]} • Match {s["relevance"]:.0f}%</span>',
                            unsafe_allow_html=True,
                        )
                        st.caption(s["excerpt"])

    # Chat Input + Quick Button Trigger
    typed_query = st.chat_input("Ask a question about your PDF...")
    user_query = triggered_prompt or typed_query

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_query)

        with st.chat_message("assistant", avatar="✨"):
            try:
                stream, sources, used_model = stream_grounded_response(
                    query=user_query,
                    vectorstore=vectorstore,
                    chat_history=st.session_state.messages[:-1],
                    api_key=api_key,
                    preferred_model=preferred_model,
                    top_k=top_k,
                    temperature=temperature,
                    answer_style=answer_style,
                )

                full_reply = st.write_stream(stream)
                st.caption(f"⚡ Answered using `{used_model}` • Grounded in {len(sources)} document passages")

                with st.expander(f"📚 Verify Sources ({len(sources)} passages retrieved)"):
                    for s in sources:
                        st.markdown(
                            f'<span class="source-badge">Source {s["id"]} • {s["source"]} • Page {s["page"]} • Match {s["relevance"]:.0f}%</span>',
                            unsafe_allow_html=True,
                        )
                        st.caption(s["excerpt"])

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": full_reply,
                        "sources": sources,
                    }
                )
            except Exception as exc:
                st.error(f"Error generating response: {exc}")


if __name__ == "__main__":
    main()
