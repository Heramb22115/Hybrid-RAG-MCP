import json
import time
import requests
import streamlit as st
from google import genai
from indexer import get_connection, index_document, init_db, search_nodes

DB_PATH = "knowledge.db"
init_db(DB_PATH)

st.set_page_config(page_title="mcp-toc-rag · Hybrid Vectorless RAG Benchmark", layout="wide")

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


def run_search(query: str, mode: str, headers: dict, api_key: str):
    if BACKEND_URL:
        return safe_post_json(
            "/search",
            {"query": query, "mode": mode, "limit": 5},
            headers,
        )
    return search_nodes(
        query=query,
        mode=mode,
        limit=5,
        db_path=DB_PATH,
        gemini_api_key=api_key or None,
    )


def get_local_tocs():
    conn = get_connection(DB_PATH)
    rows = conn.execute("SELECT doc_id, filename, toc_json FROM documents").fetchall()
    conn.close()
    return [{"doc_id": r[0], "filename": r[1], "toc": json.loads(r[2])} for r in rows]


def render_column_results(col, title: str, subtitle: str, res: dict, highlight: bool = False):
    with col:
        if highlight:
            st.success(f"**{title}**\n\n{subtitle}")
        else:
            st.info(f"**{title}**\n\n{subtitle}")

        if not res:
            st.caption("No response yet.")
            return

        m1, m2 = st.columns(2)
        m1.metric("Latency", f"{res['latency_ms']} ms")
        match_count = len(res.get("results", []))
        m2.metric("Sections Found", match_count)

        results = res.get("results", [])
        if not results:
            st.caption("No matching sections found.")
            return

        for idx, r in enumerate(results[:3], start=1):
            label = f"#{idx} Match · {r['title']} (p. {r['pages']})"
            with st.expander(label, expanded=(idx == 1 and highlight)):
                st.write(r["content"][:1800] + ("…" if len(r["content"]) > 1800 else ""))


# --- Header: What This Proves ---
st.title("mcp-toc-rag")
st.markdown(
    "> **Why this exists:** Standard vector RAG blindly chops PDFs into fragments and wastes RAM. "
    "**`mcp-toc-rag`** extracts the real **Table of Contents** into a single SQLite file and runs "
    "**exact keyword search (FTS5)** + **semantic cosine search** side by side to return **complete, unbroken sections** in milliseconds."
)

if BACKEND_URL:
    if not ensure_backend_awake(BACKEND_URL):
        st.stop()

fallback_ready = st.session_state.get("fallback_ready", False)

# --- Sidebar ---
with st.sidebar:
    st.header("1. Upload a PDF")
    uploaded = st.file_uploader("Drop a structured PDF (paper, manual, filing)", type=["pdf"])

    st.header("2. Optional API Key (BYOK)")
    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Optional. Uses your key first (no rate limit). If blank, falls back to the rate-limited demo key on Render.",
    )
    if BACKEND_URL:
        badge = "🟢 Demo key active" if fallback_ready else "🟡 Vectorless-only mode"
        st.caption(f"Backend: `{BACKEND_URL}`\n\n{badge}")
    else:
        st.caption("💻 Local SQLite mode (`knowledge.db`)")

    if uploaded and st.button("Index Document", type="primary", use_container_width=True):
        pdf_bytes = uploaded.read()
        headers = {"X-Gemini-API-Key": api_key.strip()} if api_key.strip() else {}

        with st.spinner("Extracting Table of Contents & indexing..."):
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
                f"Indexed **{stats['doc_id']}**\n\n"
                f"• {stats['sections']} unbroken sections\n"
                f"• {stats['vectors_indexed']} semantic vectors"
            )
            if stats.get("note"):
                st.info(stats["note"])

# --- Local TOC Tree Viewer ---
if not BACKEND_URL:
    tocs = get_local_tocs()
    if tocs:
        with st.expander("📑 View Extracted Table of Contents (TOC Tree)", expanded=False):
            for doc in tocs:
                st.markdown(f"**{doc['filename']}** (`{doc['doc_id']}`)")
                for node in doc["toc"]:
                    indent = "  " * max(0, node["level"] - 1)
                    st.text(f"{indent}• {node['title']}  (Pages {node['pages']})")

# --- Main Benchmark Input ---
st.divider()
query = st.text_input(
    "Ask a question to compare all 3 retrieval modes side by side:",
    placeholder="Try an exact term/section number OR a paraphrased question…",
)

if query:
    headers = {"X-Gemini-API-Key": api_key.strip()} if api_key.strip() else {}
    can_run_vec = bool(BACKEND_URL) or bool(api_key.strip())

    with st.spinner("Running Vectorless, Vector, and Hybrid RRF side by side..."):
        res_vec_less = run_search(query, "vectorless", headers, api_key.strip())
        res_vec = run_search(query, "vector", headers, api_key.strip()) if can_run_vec else None
        res_hybrid = run_search(query, "hybrid", headers, api_key.strip()) if can_run_vec else res_vec_less

    st.subheader("Side-by-Side Retrieval Benchmark")
    c1, c2, c3 = st.columns(3)

    render_column_results(
        c1,
        "1. Vectorless (TOC + FTS5)",
        "Best for exact terms, IDs & numbers. **0 API calls.**",
        res_vec_less,
    )
    if can_run_vec:
        render_column_results(
            c2,
            "2. Vector Only (Cosine BLOB)",
            "Best for paraphrased or synonym questions.",
            res_vec,
        )
        render_column_results(
            c3,
            "3. Hybrid (RRF Fusion — Winner)",
            "Fuses exact + semantic rank. Returns full unbroken section.",
            res_hybrid,
            highlight=True,
        )
    else:
        with c2:
            st.warning("Enter a Gemini API key in the sidebar to run **Vector Only** in local mode.")
        with c3:
            st.warning("Enter a Gemini API key in the sidebar to run **Hybrid RRF** in local mode.")

    # Grounded Answer synthesis using the top Hybrid sections (when visitor provides a key)
    if api_key.strip() and res_hybrid and res_hybrid.get("results"):
        st.divider()
        st.subheader("Grounded Answer (from Top Hybrid Sections)")
        context_block = "\n\n".join(
            f"[{r['title']} | Pages {r['pages']}]\n{r['content'][:2500]}"
            for r in res_hybrid["results"][:3]
        )
        with st.spinner("Synthesizing answer..."):
            try:
                client = genai.Client(api_key=api_key.strip())
                prompt = (
                    "Answer strictly using the provided document sections. "
                    "Cite exact section titles and page numbers.\n\n"
                    f"Context:\n{context_block}\n\nQuestion: {query}"
                )
                answer = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                )
                st.write(answer.text)
            except Exception as e:
                st.warning(f"LLM synthesis skipped: {e}")