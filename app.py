import streamlit as st
from google import genai
from indexer import index_document, init_db, search_nodes

DB_PATH = "knowledge.db"
init_db(DB_PATH)

st.set_page_config(page_title="mcp-toc-rag · Hybrid Vectorless RAG", layout="wide")
st.title("mcp-toc-rag")
st.caption("Local-first Hybrid RAG (TOC Tree + SQLite FTS5 + sqlite-vec RRF) · 100% BYOK")

with st.sidebar:
    st.header("1. BYOK Settings")
    api_key = st.text_input(
        "Gemini API Key (optional for Vectorless)",
        type="password",
        help="Kept only in session memory. Required only for vector/hybrid embeddings and LLM synthesis.",
    )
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
        st.warning("Enter your Gemini API key in the sidebar to run vector/hybrid search, or switch to Vectorless.")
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