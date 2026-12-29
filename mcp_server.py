import json
import os
from typing import Optional

from fastmcp import FastMCP
from indexer import get_connection, init_db, search_nodes

DB_PATH = os.environ.get("DB_PATH", "knowledge.db")
mcp = FastMCP("mcp-toc-rag")


@mcp.tool()
def list_toc(doc_id: Optional[str] = None) -> str:
    """List the hierarchical Table of Contents for indexed documents."""
    init_db(DB_PATH)
    conn = get_connection(DB_PATH)
    if doc_id:
        rows = conn.execute(
            "SELECT doc_id, filename, toc_json FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT doc_id, filename, toc_json FROM documents").fetchall()
    conn.close()

    if not rows:
        return "No documents indexed yet."

    payload = [
        {"doc_id": r[0], "filename": r[1], "toc": json.loads(r[2])}
        for r in rows
    ]
    return json.dumps(payload, indent=2)


@mcp.tool()
def read_section(node_id: str) -> str:
    """Read the complete, unbroken text of a specific section by node_id."""
    init_db(DB_PATH)
    conn = get_connection(DB_PATH)
    row = conn.execute(
        "SELECT title, page_start, page_end, content FROM sections WHERE node_id = ?",
        (node_id,),
    ).fetchone()
    conn.close()

    if not row:
        return f"Section '{node_id}' not found."

    return f"# {row[0]} (Pages {row[1]}-{row[2]})\n\n{row[3]}"


@mcp.tool()
def search_hybrid(query: str, mode: str = "vectorless", limit: int = 5) -> str:
    """
    Search indexed documents and return ranked TOC node_ids with previews.
    mode: 'vectorless' (default, zero API key), 'vector', or 'hybrid' (RRF).
    Set GEMINI_API_KEY env var to enable vector/hybrid embedding search.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    out = search_nodes(
        query=query,
        mode=mode,
        limit=limit,
        db_path=DB_PATH,
        gemini_api_key=api_key,
    )
    return json.dumps(
        {
            "mode": out["mode"],
            "latency_ms": out["latency_ms"],
            "results": [
                {k: v for k, v in r.items() if k != "content"}
                for r in out["results"]
            ],
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run()