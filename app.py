import time
import requests
import streamlit as st
from google import genai
from indexer import index_document, init_db, search_nodes

DB_PATH = "knowledge.db"
init_db(DB_PATH)

st.set_page_config(page_title="mcp-toc-rag · Hybrid Vectorless RAG", layout="wide")

# Set in Streamlit Cloud Secrets: BACKEND_URL = "https://<your-render-url>.onrender.com"
BACKEND_URL = st.secrets.get("BACKEND_URL", "").rstrip("/")


def ensure_backend_awake(base_url: str, max_attempts: int = 12, delay_sec: int = 5) -> bool:
    """Pings /health on Render free tier with graceful cold-start retries."""
    if not base_url:
        return True

    if st.session_state.get("backend_warm", False):
        return True

    status_box = st.empty()
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.get(f"{base_url}/health", timeout=6)
            if resp.status_code == 200:
                data = resp.json()
                st.session_state["backend_warm"] = True
                st.session_state["fallback_ready"] = data.get("fallback_key_configured", False)
                status_box.empty()
                return True
        except requests.RequestException:
            pass

        if attempt == 1:
            status_box.info(
                "⏳ Waking up Render backend (free tier takes ~30–60s after idle spin-down)..."
            )
        else:
            status_box.info(f"⏳ Still waking up backend… attempt {attempt}/{max_attempts}")
        time.sleep(delay_sec)

    status_box.error("⚠️ Backend didn't respond within 60 seconds. Wait a moment and click Retry.")
    if st.button("Retry Wake-Up"):
        st.session_state["backend_warm"] = False
        st.rerun()
    return False


def safe_post_json(path: str, payload: dict, headers: dict):
    try:
        r = requests.post(f"{BACKEND_URL}{path}", json=payload, headers=headers, timeout=45)
        r.raise_for_status()
        return r.json()
    except (requests.ConnectionError, requests.Timeout):
        st.session_state["backend_warm"] = False
        st.warning("Backend went to sleep or timed out. Reconnecting…")
        st.rerun()


def safe_post_file(path: str, filename: str, file_bytes: bytes, headers: dict):
    try:
        files = {"file": (filename, file_bytes, "application/pdf")}
        r = requests.post(f"{BACKEND_URL}{path}", files=files, headers=headers, timeout=90)
        r.raise_for_status()
        return r.json()
    except (requests.ConnectionError, requests.Timeout):
        st.session_state["backend_warm"] = False
        st.warning("Backend went to sleep or timed out. Reconnecting…")
        st.rerun()


# --- UI ---
st.title("mcp-toc-rag")
st.caption("Local-first Hybrid RAG (TOC Tree + SQLite FTS5 + Cosine RRF) · 100% BYOK")

if BACKEND_URL:
    if not ensure_backend_awake(BACKEND_URL):
        st.stop()

fallback_ready = st.session_state.get("fallback_ready", False)

with st.sidebar:
    st.header("1. BYOK Settings")
    api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        help="Uses your key first (no rate limit). If left blank, uses the rate-limited demo key on the backend if configured.",
    )
    if BACKEND_URL:
        badge = "🟢 Demo key active" if fallback_ready else "🟡 Vectorless demo mode"
        st.caption(f"Connected to `{BACKEND_URL}` · {badge}")
    else:
        st.caption("💻 Running in local SQLite mode (`knowledge.db`)")

    st.divider()
    st.header("2. Upload PDF")
    uploaded = st.file_uploader("Drop a structured PDF", type=["pdf"])
    if uploaded and st.button("Index Document", type="primary", use_container_width=True):
        pdf_bytes = uploaded.read()
        headers = {"X-Gemini-API-Key": api_key.strip()} if api_key.strip() else {}

        with st.spinner("Parsing TOC tree & indexing..."):
            if BACKEND_URL:
                stats = safe_post_file("/index", uploaded.name, pdf_bytes, headers)
            else:
                stats = index_document(
                    filename=uploaded.name,
                    pdf_bytes=pdf_bytes,
                    db_path=DB_PATH,
                    gemini_api_key=api_key.strip() or None,
                )

        if stats:
            st.success(
                f"Indexed **{stats['doc_id']}** · {stats['sections']} sections · "
                f"{stats['vectors_indexed']} vectors"
            )
            if stats.get("note"):
                st.info(stats["note"])

mode = st.radio(
    "Retrieval Mode",
    options=["vectorless", "vector", "hybrid"],
    format_func=lambda m: {
        "vectorless": "Vectorless (TOC + FTS5 BM25 — 0 API cost)",
        "vector": "Vector Only (Cosine BLOB)",
        "hybrid": "Hybrid (FTS5 + Cosine + RRF)",
    }[m],
    horizontal=True,
)

query = st.text_input("Ask a question about your uploaded document:")

if query:
    headers = {"X-Gemini-API-Key": api_key.strip()} if api_key.strip() else {}

    # Only block in local mode when no key is provided
    if not BACKEND_URL and mode in ("vector", "hybrid") and not api_key.strip():
        st.warning("Enter your Gemini API key in the sidebar for local vector/hybrid search, or switch to Vectorless.")
    else:
        with st.spinner("Searching..."):
            if BACKEND_URL:
                res = safe_post_json(
                    "/search",
                    {"query": query, "mode": mode, "limit": 5},
                    headers,
                )
            else:
                res = search_nodes(
                    query=query,
                    mode=mode,
                    limit=5,
                    db_path=DB_PATH,
                    gemini_api_key=api_key.strip() or None,
                )

        if res:
            c1, c2, c3 = st.columns(3)
            c1.metric("Retrieval Latency", f"{res['latency_ms']} ms")
            c2.metric("FTS5 Hits", res["fts_hits"])
            c3.metric("Vector Hits", res["vec_hits"])

            if not res["results"]:
                st.info("No matching sections found. Upload and index a PDF first.")
            else:
                # Synthesize grounded answer only when the user provided a key (or local key)
                if api_key.strip():
                    context_block = "\n\n".join(
                        f"[{r['title']} | Pages {r['pages']}]\n{r['content'][:2500]}"
                        for r in res["results"][:3]
                    )
                    with st.spinner("Synthesizing grounded answer..."):
                        try:
                            client = genai.Client(api_key=api_key.strip())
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
                        except Exception as e:
                            st.warning(f"LLM synthesis skipped: {e}")

                st.subheader("Retrieved Sections (Unbroken)")
                for r in res["results"]:
                    with st.expander(f"{r['title']} · Pages {r['pages']} · RRF {r['score']}"):
                        st.write(r["content"][:4000])