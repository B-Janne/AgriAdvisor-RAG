"""
FastAPI backend for AgriAdvisor-RAG.

Wraps AgricultureRAGSystem (from rag_response_generator.py) behind a small
REST API and serves the chat frontend from ./static.

"""

import os
import threading
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag_response_generator import AgricultureRAGSystem

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
DB_PATH = os.getenv("RAG_DB_PATH", "agriculture_rag.db")

# Guards access to the shared SQLite-backed RAG system, since FastAPI can run
# request handlers on different worker threads. Requires
# sqlite3.connect(..., check_same_thread=False) in rag_retrieval_engine.py.
rag_lock = threading.Lock()

app = FastAPI(title="AgriAdvisor-RAG API")

# Loosen for local dev; tighten allow_origins before deploying publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_system: Optional[AgricultureRAGSystem] = None


@app.on_event("startup")
def load_rag_system() -> None:
    global rag_system
    mode = "online" if API_KEY else "offline"
    rag_system = AgricultureRAGSystem(db_path=DB_PATH, gemini_api_key=API_KEY, mode=mode)
    if mode == "offline":
        print("⚠️  No GEMINI_API_KEY found — running in offline/retrieval-only mode.")


@app.on_event("shutdown")
def close_rag_system() -> None:
    if rag_system:
        rag_system.close()


class AskRequest(BaseModel):
    question: str
    method: str = "hybrid"  # "vector" | "keyword" | "hybrid"


class Source(BaseModel):
    id: Optional[int] = None
    question: str
    answer: str
    score: float
    method: Optional[str] = None


class Metadata(BaseModel):
    query: str
    method: str
    response_time: float
    model: str
    num_sources: int


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
    metadata: Metadata


@app.post("/api/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if payload.method not in {"vector", "keyword", "hybrid"}:
        raise HTTPException(status_code=400, detail="method must be vector, keyword, or hybrid.")
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system is not ready yet.")
    try:
        with rag_lock:
            result = rag_system.ask(payload.question, method=payload.method)
        return result
    except Exception as exc:  # surfaces retrieval/generation errors to the UI
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "mode": rag_system.mode if rag_system else "not_loaded"}


# --- Serve the chat frontend ---
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse("static/index.html")