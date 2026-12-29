import time
import requests
import streamlit as st
from google import genai
from indexer import index_document, init_db, search_nodes

DB_PATH = "knowledge.db"
init_db(DB_PATH)

st.set_page_config(page_title="mcp-toc-rag · Hybrid Vectorless RAG", layout="wide")

# Optional remote backend URL (set in .streamlit/secrets.toml or Streamlit Cloud Secrets)
# Leave unset to run purely against local SQLite (knowledge.db).
BACKEND_URL = st.secrets.get("BACKEND_URL", "").rstrip("/")


def ensure_backend_awake(base_url: str, max_attempts: int = 12, delay_sec: int = 5) -> bool:
    """Pings /health on Render free tier with graceful cold-start retries."""
    if not base_url:
        return True  # Local/standalone SQLite mode — no remote wake-up needed

    if st.session_state.get("backend_warm", False):
        return True

    status_box = st.empty()
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.get(f"{base_url}/health", timeout=6)
            if resp.status_code == 200:
                st.session_state["backend_warm"] = True
                status_box.empty()
                return True
        except requests.RequestException:
            pass

        if attempt == 1:
            status_box.info(
                "⏳ Waking up Render backend (free tier takes ~30–60s after idle spin-down)..."
            )
        else:
            status_box.info(
                f"⏳ Still waking up backend… attempt {attempt}/{max_attempts}"
            )
        time.sleep(delay_sec)

    status_box.error(
        "⚠️ Backend didn't respond within 60 seconds. Wait a moment and click Retry."
    )
    if st.button("Retry Wake-Up"):
        st.session_state["backend_warm"] = False
        st.rerun()
    return False


def safe_post(path: str, **kwargs):
    """Wrapper for future remote POST calls that resets warm state on timeout/sleep."""
    try:
        r = requests.post(f"{BACKEND_URL}{path}", timeout=30, **kwargs)
        r.raise_for_status()
        return r.json()
    except (requests.ConnectionError, requests.Timeout):
        st.session_state["backend_warm"] = False
        st.warning("Backend went to sleep or timed out. Reconnecting…")
        st.rerun()


# --- UI ---
st.title("mcp-toc-rag")
st.caption("Local-first Hybrid RAG (TOC Tree + SQLite FTS5 + sqlite-vec RRF) · 100% BYOK")

if BACKEND_URL:
    if not ensure_backend_awake(BACKEND_URL):
        st.stop()

with st.sidebar:
    st.header("1. BYOK Settings")
    api_key = st.text_input(
        "Gemini API Key (optional for Vectorless)",
        type="password",
        help="Kept only in session memory. Required only for vector/hybrid embeddings and LLM synthesis.",
    )
    if BACKEND_URL:
        st.caption(f"🟢 Connected to backend: `{BACKEND_URL}`")
    else:
        st.caption("💻 Running in local SQLite mode (`knowledge.db`)")

    st.divider()
    st.header("2. Upload PDF")
    uploaded = st.file_uploader("Drop a structured PDF", type=["pdf"])
    if uploaded and st.button("Index Document", type="primary", use_container_width=True):
        with st.spinner("Parsing TOC tree & indexing into SQLite..."):
            stats = index_document(
                filename=uploaded.name,
                pdf_bytes=uploaded.read(),
                db_path=DB_PATH,
                gemini_api_key=api_key or None,
            )
        st.success(
            f"Indexed **{stats['doc_id']}** · {stats['sections']} sections · "
            f"{stats['vectors_indexed']} vectors"
        )

mode = st.radio(
    "Retrieval Mode",
    options=["vectorless", "vector", "hybrid"],
    format_func=lambda m: {
        "vectorless": "Vectorless (TOC + FTS5 BM25 — 0 API cost)",
        "vector": "Vector Only (sqlite-vec)",
        "hybrid": "Hybrid (FTS5 + sqlite-vec + RRF)",
    }[m],
    horizontal=True,
)

query = st.text_input("Ask a question about your uploaded document:")

if query:
    if mode in ("vector", "hybrid") and not api_key:
        st.warning(
            "Enter your Gemini API key in the sidebar to run vector/hybrid search, or switch to Vectorless."
        )
    else:
        res = search_nodes(
            query=query,
            mode=mode,
            limit=5,
            db_path=DB_PATH,
            gemini_api_key=api_key or None,
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Retrieval Latency", f"{res['latency_ms']} ms")
        c2.metric("FTS5 Hits", res["fts_hits"])
        c3.metric("Vector Hits", res["vec_hits"])

        if not res["results"]:
            st.info("No matching sections found. Make sure you've uploaded and indexed a PDF first.")
        else:
            if api_key:
                context_block = "\n\n".join(
                    f"[{r['title']} | Pages {r['pages']}]\n{r['content'][:2500]}"
                    for r in res["results"][:3]
                )
                with st.spinner("Synthesizing grounded answer..."):
                    client = genai.Client(api_key=api_key)
                    prompt = (
                        "Answer the question strictly using the provided document sections. "
                        "Cite exact section titles and page numbers.\n\n"
                        f"Context:\n{context_block}\n\nQuestion: {query}"
                    )
                    answer = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt,
                    )
                st.subheader("Grounded Answer")
                st.write(answer.text)

            st.subheader("Retrieved Sections (Unbroken)")
            for r in res["results"]:
                with st.expander(f"{r['title']} · Pages {r['pages']} · RRF {r['score']}"):
                    st.write(r["content"][:4000])