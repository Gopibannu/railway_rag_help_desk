import time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from helpdesk.pipeline import ask
from helpdesk.sql import get_db_path

app = FastAPI(
    title="Synapse Five — Railway Passenger Help Desk API",
    version="1.0.0",
    description="Multilingual RAG + Read-Only Text-to-SQL API for Indian Railways inquiries.",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, description="Passenger question in English, Hindi, or Hinglish")


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]] = []
    sql_query: Optional[str] = None
    dont_know: bool = False
    route: str
    latency_ms: int


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "synapse-five-helpdesk",
        "db_path": get_db_path(),
    }


@app.post("/ask", response_model=QueryResponse)
def ask_endpoint(payload: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    try:
        result = ask(payload.question.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline execution error: {exc}") from exc

    latency_ms = int((time.perf_counter() - t0) * 1000)
    route = "text_to_sql" if result.get("sql_query") else "document_rag"

    return QueryResponse(
        answer=result.get("answer", ""),
        sources=result.get("sources", []),
        sql_query=result.get("sql_query"),
        dont_know=bool(result.get("dont_know", False)),
        route=route,
        latency_ms=latency_ms,
    )
