import os
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

from indexer import index_document, init_db, search_nodes

DB_PATH = os.environ.get("DB_PATH", "knowledge.db")
init_db(DB_PATH)

app = FastAPI(title="mcp-toc-rag API")


class SearchRequest(BaseModel):
    query: str
    mode: str = "vectorless"  # 'vectorless' | 'vector' | 'hybrid'
    limit: int = 5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/index")
async def index_pdf(
    file: UploadFile = File(...),
    x_gemini_api_key: Optional[str] = Header(default=None),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    pdf_bytes = await file.read()
    stats = index_document(
        filename=file.filename,
        pdf_bytes=pdf_bytes,
        db_path=DB_PATH,
        gemini_api_key=x_gemini_api_key or None,
    )
    return stats


@app.post("/search")
def search_docs(
    req: SearchRequest,
    x_gemini_api_key: Optional[str] = Header(default=None),
):
    return search_nodes(
        query=req.query,
        mode=req.mode,
        limit=req.limit,
        db_path=DB_PATH,
        gemini_api_key=x_gemini_api_key or None,
    )