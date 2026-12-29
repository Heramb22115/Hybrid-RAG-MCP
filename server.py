import os
import time
from collections import defaultdict
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from pydantic import BaseModel

from indexer import index_document, init_db, search_nodes

DB_PATH = os.environ.get("DB_PATH", "knowledge.db")
FALLBACK_LIMIT_PER_HOUR = int(os.environ.get("FALLBACK_LIMIT_PER_HOUR", "5"))

# In-memory per-IP timestamp tracker for fallback key usage only
_ip_hits: Dict[str, List[float]] = defaultdict(list)

init_db(DB_PATH)

app = FastAPI(title="mcp-toc-rag API")


class SearchRequest(BaseModel):
    query: str
    mode: str = "vectorless"  # 'vectorless' | 'vector' | 'hybrid'
    limit: int = 5


def _check_fallback_quota(client_ip: str) -> bool:
    """Allows up to FALLBACK_LIMIT_PER_HOUR fallback-key calls per IP."""
    now = time.time()
    window_start = now - 3600.0
    hits = [t for t in _ip_hits[client_ip] if t > window_start]
    if len(hits) >= FALLBACK_LIMIT_PER_HOUR:
        _ip_hits[client_ip] = hits
        return False
    hits.append(now)
    _ip_hits[client_ip] = hits
    return True


def resolve_api_key(user_key: Optional[str], request: Request) -> Optional[str]:
    """
    1. If visitor supplied their own key (BYOK), always use it (no rate limit).
    2. Otherwise fall back to Render's GEMINI_API_KEY with a per-IP hourly cap.
    """
    if user_key and user_key.strip():
        return user_key.strip()

    env_key = os.environ.get("GEMINI_API_KEY")
    if not env_key:
        return None

    forwarded = request.headers.get("x-forwarded-for")
    client_ip = forwarded.split(",")[0].strip() if forwarded else (
        request.client.host if request.client else "unknown"
    )

    if not _check_fallback_quota(client_ip):
        return None  # Gracefully degrades to Vectorless FTS5 if cap is reached

    return env_key


@app.get("/health")
def health():
    return {
        "status": "ok",
        "fallback_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
    }


@app.post("/index")
async def index_pdf(
    request: Request,
    file: UploadFile = File(...),
    x_gemini_api_key: Optional[str] = Header(default=None),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    api_key = resolve_api_key(x_gemini_api_key, request)

    try:
        stats = index_document(
            filename=file.filename,
            pdf_bytes=pdf_bytes,
            db_path=DB_PATH,
            gemini_api_key=api_key,
        )
    except Exception:
        # If embedding fails (e.g. 429 quota), still index Vectorless TOC + FTS5
        stats = index_document(
            filename=file.filename,
            pdf_bytes=pdf_bytes,
            db_path=DB_PATH,
            gemini_api_key=None,
        )
        stats["note"] = "Indexed in Vectorless mode (embedding skipped/rate-limited)."

    return stats


@app.post("/search")
def search_docs(
    request: Request,
    req: SearchRequest,
    x_gemini_api_key: Optional[str] = Header(default=None),
):
    api_key = (
        resolve_api_key(x_gemini_api_key, request)
        if req.mode in ("vector", "hybrid")
        else None
    )
    return search_nodes(
        query=req.query,
        mode=req.mode,
        limit=req.limit,
        db_path=DB_PATH,
        gemini_api_key=api_key,
    )