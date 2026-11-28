import os
import time
import numpy as np
import fitz  # PyMuPDF
import faiss
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()

st.set_page_config(
    page_title="HR Policy Assistant"
)

REFUSAL_MESSAGE = (
    "I'm sorry, the provided policy document does not contain information "
    "regarding this question."
)

EMBEDDING_MODELS = [
    "gemini-embedding-001",
    "gemini-embedding-2",
]

GENERATION_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

SAMPLE_QUESTIONS = [
    "How many sick leaves can an employee take annually?",
    "What is the carry forward rule for earned leave?",
    "What is the monthly home internet stipend?",
    "Does the company offer pet insurance?",
]

TOPIC_PROMPTS = {
    "Leave & Sick Time": "Summarize all sick leave, earned leave, and annual leave rules.",
    "Work Hours & Remote Work": "What are the standard working hours, shift timings, and remote or hybrid work policies?",
    "Pay, Stipends & Benefits": "What allowances, stipends, reimbursements, or employee benefits are listed?",
    "Notice Period & Exit": "What is the notice period and offboarding policy for employees?",
}

WARM_SAND_THEME = {
    "page_bg": "#FAF3E8",
    "sidebar_bg": "#F2E6D5",
    "surface_bg": "#FFFDF9",
    "surface_hover": "#FEF7EC",
    "text_color": "#291D14",
    "muted_text": "#6B5744",
    "border_color": "#DEC9AD",
    "primary": "#C2410C",
    "primary_hover": "#9A3412",
    "banner_bg": "linear-gradient(125deg, #7C2D12 0%, #9A3412 55%, #854D0E 100%)",
    "badge_bg": "#FFEDD5",
    "badge_text": "#9A3412",
    "input_bg": "#FFFDF9",
}


def apply_warm_sand_theme():
    """Apply full-page Warm Sand background, sidebar, input, chat, and component colors."""
    t = WARM_SAND_THEME
    st.markdown(
        f"""
        <style>
            .stApp,
            div[data-testid="stAppViewContainer"],
            section[data-testid="stMain"],
            div[data-testid="stHeader"] {{
                background-color: {t["page_bg"]} !important;
                color: {t["text_color"]} !important;
            }}

            section[data-testid="stSidebar"] {{
                background-color: {t["sidebar_bg"]} !important;
                border-right: 1px solid {t["border_color"]} !important;
            }}

            section[data-testid="stSidebar"] * {{
                color: {t["text_color"]};
            }}

            div[data-testid="stBottom"],
            div[data-testid="stBottom"] > div,
            div[data-testid="stChatInput"],
            div[data-testid="stChatInput"] > div {{
                background-color: {t["page_bg"]} !important;
            }}

            div[data-testid="stChatInput"] textarea {{
                background-color: {t["input_bg"]} !important;
                color: {t["text_color"]} !important;
                border: 1px solid {t["border_color"]} !important;
            }}

            div[data-baseweb="select"] > div,
            div[data-testid="stFileUploaderDropzone"] {{
                background-color: {t["surface_bg"]} !important;
                color: {t["text_color"]} !important;
                border-color: {t["border_color"]} !important;
            }}

            .policy-banner {{
                background: {t["banner_bg"]};
                padding: 1.4rem 1.7rem;
                border-radius: 16px;
                color: #FFFFFF !important;
                margin-bottom: 1.1rem;
                border: 1px solid rgba(255, 255, 255, 0.14);
                box-shadow: 0 10px 28px rgba(124, 45, 18, 0.16);
            }}
            .policy-banner h1 {{
                color: #FFFFFF !important;
                margin: 0 0 0.35rem 0;
                font-size: 1.8rem;
                font-weight: 700;
            }}
            .policy-banner p {{
                color: rgba(255, 255, 255, 0.92) !important;
                margin: 0;
                font-size: 0.96rem;
            }}
            .status-pill {{
                display: inline-block;
                background: {t["badge_bg"]};
                color: {t["badge_text"]} !important;
                padding: 0.25rem 0.75rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 600;
                margin-bottom: 0.65rem;
            }}

            div[data-testid="stMetric"] {{
                background-color: {t["surface_bg"]} !important;
                border: 1px solid {t["border_color"]} !important;
                padding: 0.65rem 0.75rem;
                border-radius: 12px;
            }}
            div[data-testid="stMetric"] label,
            div[data-testid="stMetric"] div {{
                color: {t["text_color"]} !important;
            }}

            .stButton > button {{
                background-color: {t["surface_bg"]} !important;
                color: {t["text_color"]} !important;
                border: 1px solid {t["border_color"]} !important;
                border-radius: 10px;
                transition: all 0.18s ease;
                font-weight: 500;
            }}
            .stButton > button:hover {{
                background-color: {t["surface_hover"]} !important;
                border-color: {t["primary"]} !important;
                transform: translateY(-1px);
            }}
            .stButton > button[kind="primary"] {{
                background-color: {t["primary"]} !important;
                border-color: {t["primary"]} !important;
                color: #FFFFFF !important;
            }}
            .stButton > button[kind="primary"]:hover {{
                background-color: {t["primary_hover"]} !important;
                border-color: {t["primary_hover"]} !important;
                color: #FFFFFF !important;
            }}

            div[data-testid="stExpander"] {{
                background-color: {t["surface_bg"]} !important;
                border: 1px solid {t["border_color"]} !important;
                border-radius: 12px;
            }}

            div[data-testid="stChatMessage"] {{
                background-color: {t["surface_bg"]} !important;
                border: 1px solid {t["border_color"]} !important;
                border-radius: 14px;
                padding: 0.5rem 0.85rem;
                margin-bottom: 0.55rem;
            }}

            .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1,
            .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stCaption {{
                color: {t["text_color"]} !important;
            }}
            .stCaption {{
                color: {t["muted_text"]} !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_gemini_client() -> genai.Client:
    """Create a cached Gemini client from GEMINI_API_KEY in environment/.env."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Add GEMINI_API_KEY=your_key to your .env file "
            "or set it as a system environment variable, then restart the app."
        )
    return genai.Client(api_key=api_key)


def extract_and_chunk_pdf(
    file_bytes: bytes, chunk_size: int = 1000, overlap: int = 200
) -> list[dict]:
    """Extract text page-by-page and split into overlapping chunks with page metadata."""
    chunks = []
    step = max(1, chunk_size - overlap)

    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_index, page in enumerate(doc):
            text = page.get_text("text").strip()
            if not text:
                continue

            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append({
                        "page": page_index + 1,
                        "text": chunk_text,
                    })
                if end >= len(text):
                    break
                start += step

    return chunks


def _embed_with_retry(
    client: genai.Client,
    batch: list[str],
    models: list[str],
    max_retries: int = 3,
) -> list[list[float]]:
    """Embed a batch of strings with retry and fallback across embedding models."""
    last_error = None

    for model_name in models:
        for attempt in range(max_retries):
            try:
                response = client.models.embed_content(
                    model=model_name,
                    contents=batch,
                )
                return [emb.values for emb in response.embeddings]
            except APIError as e:
                last_error = e
                code = getattr(e, "code", None)
                if code in (429, 500, 503) or any(
                    s in str(e)
                    for s in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                ):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("Failed to generate embeddings.")


def embed_texts(
    client: genai.Client,
    texts: list[str],
    models: list[str] | None = None,
    batch_size: int = 20,
    pause_seconds: float = 0.25,
) -> np.ndarray:
    """Generate L2-normalized float32 embeddings via Gemini API."""
    model_list = models or EMBEDDING_MODELS
    all_vectors = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        vectors = _embed_with_retry(client, batch, model_list)
        all_vectors.extend(vectors)

        if i + batch_size < len(texts) and pause_seconds > 0:
            time.sleep(pause_seconds)

    arr = np.array(all_vectors, dtype="float32")
    faiss.normalize_L2(arr)
    return arr


@st.cache_resource(show_spinner=False)
def build_vector_index(file_bytes: bytes):
    """Extract chunks, compute Gemini embeddings, and build a FAISS cosine-similarity index."""
    client = get_gemini_client()
    chunks = extract_and_chunk_pdf(file_bytes)
    if not chunks:
        return None, []

    embeddings = embed_texts(client, [c["text"] for c in chunks])
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, chunks


def retrieve_chunks(
    client: genai.Client,
    index: faiss.IndexFlatIP,
    chunks: list[dict],
    query: str,
    top_k: int = 4,
) -> list[dict]:
    """Embed the user query and retrieve top-k chunks with cosine similarity scores."""
    q_vec = embed_texts(client, [query], batch_size=1, pause_seconds=0.0)
    scores, indices = index.search(q_vec, min(top_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        item = chunks[idx].copy()
        item["score"] = float(score)
        results.append(item)
    return results


def generate_grounded_answer(
    client: genai.Client,
    retrieved: list[dict],
    query: str,
    min_similarity: float = 0.25,
    models: list[str] | None = None,
) -> tuple[str, list[dict], str]:
    """Generate a page-cited answer strictly from chunks meeting min_similarity."""
    relevant_chunks = [
        item for item in retrieved if item["score"] >= min_similarity
    ]
    if not relevant_chunks:
        return REFUSAL_MESSAGE, [], "none"

    context_block = "\n\n---\n\n".join(
        f"[Page {item['page']}]: {item['text']}" for item in relevant_chunks
    )

    system_instruction = (
        "You are a helpful, strict HR Policy Assistant. Answer ONLY using the provided Policy Context.\n"
        "Rules:\n"
        f"1. If the answer is not explicitly stated in the context, respond ONLY with: "
        f"\"{REFUSAL_MESSAGE}\"\n"
        "2. Do NOT use outside knowledge, make assumptions, or extrapolate.\n"
        "3. Cite the exact page number(s) for every claim you make.\n"
        "4. Format lists or numbers clearly so employees can scan them easily."
    )

    prompt = f"Policy Context:\n{context_block}\n\nQuestion: {query}"
    candidate_models = models or GENERATION_MODELS
    last_error = None

    for model_name in candidate_models:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0,
                    ),
                )
                answer = (response.text or "").strip() or REFUSAL_MESSAGE
                return answer, relevant_chunks, model_name
            except APIError as e:
                last_error = e
                code = getattr(e, "code", None)
                if code in (429, 500, 503) or any(
                    s in str(e)
                    for s in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                ):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise

    if last_error is not None:
        raise last_error
    return REFUSAL_MESSAGE, relevant_chunks, "none"


def render_sources(sources: list[dict]):
    """Render retrieved policy snippets and similarity scores inside an expander."""
    with st.expander(f"View Policy Sources ({len(sources)} matched)"):
        if not sources:
            st.caption("No document sections met the minimum relevance threshold.")
            return
        for i, item in enumerate(sources, 1):
            st.markdown(
                f"**Source {i} — Page {item['page']}** · Match score: `{item['score']:.2f}`"
            )
            st.info(item["text"])


# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_file" not in st.session_state:
    st.session_state.active_file = None
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

apply_warm_sand_theme()


# --- Sidebar: Document Upload FIRST + Interactive Controls ---
with st.sidebar:
    st.markdown("## Policy Document")
    uploaded_file = st.file_uploader(
        "Upload HR Policy PDF",
        type="pdf",
        help="Upload a company policy handbook PDF to start chatting.",
    )

    doc_stats_container = st.container()
    topic_explorer_container = st.container()

    st.divider()
    st.markdown("## Chat & Retrieval Controls")
    with st.expander("Retrieval Settings", expanded=False):
        top_k = st.slider("Top chunks retrieved", min_value=2, max_value=8, value=4)
        min_sim = st.slider(
            "Relevance threshold",
            min_value=0.0,
            max_value=0.8,
            value=0.25,
            step=0.05,
            help="Higher values enforce stricter semantic matching.",
        )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Clear Chat", use_container_width=True, disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()
    with btn_col2:
        if st.button(
            "Reset",
            use_container_width=True,
            disabled=not uploaded_file and not st.session_state.messages,
        ):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()


# --- Main Banner Header ---
status_label = "● Document Indexed & Ready" if uploaded_file else "○ Awaiting Policy PDF"
st.markdown(
    f"""
    <div class="policy-banner">
        <span class="status-pill">{status_label}</span>
        <h1>Employee Policy Assistant</h1>
        <p>Grounded answers from your uploaded HR policy PDF with page citations and hallucination guardrails.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not uploaded_file:
    st.info("👆 Upload your HR Policy PDF at the top of the sidebar to get started.")
    st.stop()

file_signature = f"{uploaded_file.name}_{uploaded_file.size}"
if st.session_state.active_file != file_signature:
    st.session_state.active_file = file_signature
    st.session_state.messages = []

try:
    with st.spinner("Extracting text, generating embeddings, and indexing..."):
        index, chunks = build_vector_index(uploaded_file.getvalue())

    if not index:
        st.error("No readable text found in this PDF. Please upload a text-based PDF (not a scanned image).")
        st.stop()

    total_pages = max(c["page"] for c in chunks)

    with doc_stats_container:
        st.success(f"Active: **{uploaded_file.name}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Pages", total_pages)
        m2.metric("Chunks", len(chunks))
        m3.metric("Chats", len([m for m in st.session_state.messages if m["role"] == "user"]))

    with topic_explorer_container:
        st.markdown("### Interactive Topic Explorer")
        selected_topic = st.selectbox(
            "Pick a policy area",
            options=list(TOPIC_PROMPTS.keys()),
            label_visibility="collapsed",
        )
        if st.button(f"Ask about {selected_topic}", type="primary", use_container_width=True):
            st.session_state.pending_prompt = TOPIC_PROMPTS[selected_topic]
            st.rerun()

        with st.expander("Inspect Page Chunks"):
            page_choice = st.selectbox(
                "Select page",
                options=sorted({c["page"] for c in chunks}),
                format_func=lambda p: f"Page {p}",
                key="sidebar_page_select",
            )
            page_chunks = [c for c in chunks if c["page"] == page_choice]
            for idx, pc in enumerate(page_chunks, 1):
                st.caption(f"Chunk {idx} (Page {pc['page']})")
                st.text(pc["text"][:280] + ("..." if len(pc["text"]) > 280 else ""))

    if not st.session_state.messages:
        st.markdown("#### Quick-Start Sample Questions")
        cols = st.columns(2)
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            if cols[idx % 2].button(f"💬 {sample}", key=f"sample_{idx}", use_container_width=True):
                st.session_state.pending_prompt = sample
                st.rerun()
        st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                render_sources(msg["sources"])

    typed_prompt = st.chat_input("Ask a question about company policies...")
    user_prompt = typed_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if user_prompt:
        user_prompt = user_prompt.strip()
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            client = get_gemini_client()
            with st.spinner("Searching policy clauses..."):
                retrieved = retrieve_chunks(client, index, chunks, user_prompt, top_k=top_k)
                answer, used_sources, used_model = generate_grounded_answer(
                    client, retrieved, user_prompt, min_similarity=min_sim
                )

            st.markdown(answer)
            if used_model != "none":
                st.caption(f"Verified via `{used_model}`")
            render_sources(used_sources)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": used_sources,
        })

except ValueError as e:
    st.error(str(e))
except APIError as e:
    st.error(f"Gemini API temporarily unavailable or quota exceeded: {e}")