import json
import sqlite3
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymupdf as fitz
from google import genai
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768  # Matryoshka reduction for small SQLite footprint


def serialize_f32(vector: List[float]) -> bytes:
    """Packs float list into raw bytes for SQLite BLOB storage."""
    return struct.pack(f"{len(vector)}f", *vector)


def get_connection(db_path: str = "knowledge.db") -> sqlite3.Connection:
    return sqlite3.connect(db_path, check_same_thread=False)


def init_db(db_path: str = "knowledge.db") -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            toc_json TEXT NOT NULL,
            created_at REAL NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS sections (
            node_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            title TEXT NOT NULL,
            level INTEGER NOT NULL,
            page_start INTEGER,
            page_end INTEGER,
            content TEXT NOT NULL,
            FOREIGN KEY (doc_id) REFERENCES documents (doc_id)
        )
    """)

    # Vectorless lexical search (BM25)
    cur.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS sections_fts USING fts5(
            node_id UNINDEXED,
            doc_id UNINDEXED,
            title,
            content,
            tokenize='porter unicode61'
        )
    """)

    # Lightweight semantic search stored as raw float32 BLOB (works on any Python build)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sections_vec (
            node_id TEXT PRIMARY KEY,
            embedding BLOB NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def extract_pdf_sections(pdf_bytes: bytes, doc_id: str) -> Tuple[List[Dict], List[Dict]]:
    """Extracts TOC tree and unbroken section blocks from a PDF."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    raw_toc = doc.get_toc()  # [(level, title, page_num), ...]
    total_pages = len(doc)

    sections: List[Dict] = []
    toc_tree: List[Dict] = []

    if raw_toc:
        for i, (level, title, start_page) in enumerate(raw_toc):
            start_idx = max(0, start_page - 1)
            if i + 1 < len(raw_toc):
                end_idx = max(start_idx, raw_toc[i + 1][2] - 1)
            else:
                end_idx = total_pages - 1

            pages_text = [
                doc[p].get_text("text")
                for p in range(start_idx, min(end_idx + 1, total_pages))
            ]
            content = "\n".join(pages_text).strip()
            node_id = f"{doc_id}::s{i+1}"

            node = {
                "node_id": node_id,
                "doc_id": doc_id,
                "title": title.strip() or f"Section {i+1}",
                "level": level,
                "page_start": start_idx + 1,
                "page_end": end_idx + 1,
                "content": content or f"(See pages {start_idx+1}-{end_idx+1})",
            }
            sections.append(node)
            toc_tree.append({
                "node_id": node_id,
                "title": node["title"],
                "level": level,
                "pages": f"{node['page_start']}-{node['page_end']}",
            })
    else:
        # Fallback: page-level nodes if PDF has no embedded bookmarks
        for p in range(total_pages):
            text = doc[p].get_text("text").strip()
            if not text:
                continue
            node_id = f"{doc_id}::p{p+1}"
            first_line = text.splitlines()[0][:80] if text.splitlines() else f"Page {p+1}"
            node = {
                "node_id": node_id,
                "doc_id": doc_id,
                "title": f"Page {p+1}: {first_line}",
                "level": 1,
                "page_start": p + 1,
                "page_end": p + 1,
                "content": text,
            }
            sections.append(node)
            toc_tree.append({
                "node_id": node_id,
                "title": node["title"],
                "level": 1,
                "pages": f"{p+1}",
            })

    doc.close()
    return toc_tree, sections


def embed_texts_byok(texts: List[str], api_key: str) -> List[List[float]]:
    """Generates Matryoshka 768-dim embeddings with rate-limit-friendly batching."""
    client = genai.Client(api_key=api_key)
    embeddings: List[List[float]] = []
    batch_size = 16

    for i in range(0, len(texts), batch_size):
        batch = [t[:6000] for t in texts[i : i + batch_size]]
        for attempt in range(3):
            try:
                res = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM),
                )
                embeddings.extend([e.values for e in res.embeddings])
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))

    return embeddings


def index_document(
    filename: str,
    pdf_bytes: bytes,
    db_path: str = "knowledge.db",
    gemini_api_key: Optional[str] = None,
) -> Dict:
    """Indexes a PDF atomically into TOC + FTS5 + optional BLOB embeddings."""
    init_db(db_path)
    doc_id = Path(filename).stem.replace(" ", "_").lower()
    toc_tree, sections = extract_pdf_sections(pdf_bytes, doc_id)

    conn = get_connection(db_path)
    cur = conn.cursor()

    # Clear old version of the same doc_id
    cur.execute("SELECT node_id FROM sections WHERE doc_id = ?", (doc_id,))
    old_nodes = [r[0] for r in cur.fetchall()]
    for nid in old_nodes:
        cur.execute("DELETE FROM sections_vec WHERE node_id = ?", (nid,))
    cur.execute("DELETE FROM sections_fts WHERE doc_id = ?", (doc_id,))
    cur.execute("DELETE FROM sections WHERE doc_id = ?", (doc_id,))
    cur.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    # Insert document + TOC
    cur.execute(
        "INSERT INTO documents (doc_id, filename, toc_json, created_at) VALUES (?, ?, ?, ?)",
        (doc_id, filename, json.dumps(toc_tree), time.time()),
    )

    for s in sections:
        cur.execute(
            """INSERT INTO sections (node_id, doc_id, title, level, page_start, page_end, content)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                s["node_id"],
                s["doc_id"],
                s["title"],
                s["level"],
                s["page_start"],
                s["page_end"],
                s["content"],
            ),
        )
        cur.execute(
            "INSERT INTO sections_fts (node_id, doc_id, title, content) VALUES (?, ?, ?, ?)",
            (s["node_id"], s["doc_id"], s["title"], s["content"]),
        )

    vec_count = 0
    if gemini_api_key and sections:
        texts_to_embed = [f"{s['title']}\n\n{s['content']}" for s in sections]
        vectors = embed_texts_byok(texts_to_embed, gemini_api_key)
        for s, vec in zip(sections, vectors):
            cur.execute(
                "INSERT INTO sections_vec (node_id, embedding) VALUES (?, ?)",
                (s["node_id"], serialize_f32(vec)),
            )
            vec_count += 1

    conn.commit()
    conn.close()
    return {"doc_id": doc_id, "sections": len(sections), "vectors_indexed": vec_count}


def _fts_search(conn: sqlite3.Connection, query: str, limit: int = 10) -> List[str]:
    clean_q = " ".join(w for w in query.replace('"', "").split() if len(w) > 1)
    if not clean_q:
        return []
    fts_expr = " OR ".join(f'"{w}"*' for w in clean_q.split()[:12])
    cur = conn.execute(
        """SELECT node_id FROM sections_fts
           WHERE sections_fts MATCH ?
           ORDER BY bm25(sections_fts)
           LIMIT ?""",
        (fts_expr, limit),
    )
    return [r[0] for r in cur.fetchall()]


def _vec_search(conn: sqlite3.Connection, query: str, api_key: str, limit: int = 10) -> List[str]:
    q_vec = np.array(embed_texts_byok([query], api_key)[0], dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return []

    rows = conn.execute("SELECT node_id, embedding FROM sections_vec").fetchall()
    if not rows:
        return []

    scored = []
    for nid, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        denom = q_norm * np.linalg.norm(vec)
        sim = float(np.dot(q_vec, vec) / denom) if denom > 0 else 0.0
        scored.append((sim, nid))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [nid for _, nid in scored[:limit]]


def search_nodes(
    query: str,
    mode: str = "hybrid",
    limit: int = 5,
    db_path: str = "knowledge.db",
    gemini_api_key: Optional[str] = None,
) -> Dict:
    """Runs vectorless (FTS5), vector (numpy cosine), or RRF hybrid retrieval."""
    init_db(db_path)
    conn = get_connection(db_path)
    t0 = time.perf_counter()

    fts_ids: List[str] = []
    vec_ids: List[str] = []

    if mode in ("vectorless", "hybrid"):
        fts_ids = _fts_search(conn, query, limit=12)

    if mode in ("vector", "hybrid") and gemini_api_key:
        try:
            vec_ids = _vec_search(conn, query, gemini_api_key, limit=12)
        except Exception:
            vec_ids = []

    # Reciprocal Rank Fusion (k = 60)
    scores: Dict[str, float] = {}
    k = 60.0
    for rank, nid in enumerate(fts_ids, start=1):
        scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank)
    for rank, nid in enumerate(vec_ids, start=1):
        scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank)

    ranked_ids = [
        nid for nid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ][:limit]

    results = []
    for nid in ranked_ids:
        row = conn.execute(
            "SELECT node_id, doc_id, title, page_start, page_end, content FROM sections WHERE node_id = ?",
            (nid,),
        ).fetchone()
        if row:
            results.append({
                "node_id": row[0],
                "doc_id": row[1],
                "title": row[2],
                "pages": f"{row[3]}-{row[4]}",
                "score": round(scores[nid], 5),
                "preview": row[5][:350] + ("..." if len(row[5]) > 350 else ""),
                "content": row[5],
            })

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    conn.close()
    return {
        "mode": mode,
        "latency_ms": elapsed_ms,
        "fts_hits": len(fts_ids),
        "vec_hits": len(vec_ids),
        "results": results,
    }