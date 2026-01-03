from __future__ import annotations

from functools import lru_cache
from fastapi import FastAPI, HTTPException, Response

from app.schemas import QueryRequest, QueryResponse, RetrievedChunk, Citation, ReindexResponse
from app.rag import RagEngine, RagError

app = FastAPI(title="RAG Knowledge Base API", version="1.0.0")


@lru_cache
def get_engine() -> RagEngine:
    return RagEngine()


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.post("/reindex", response_model=ReindexResponse)
def reindex() -> ReindexResponse:
    try:
        n = get_engine().reindex()
        return ReindexResponse(ok=True, chunks_indexed=n)
    except RagError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    try:
        answer, retrieved = get_engine().answer(req.question, req.top_k)

        retrieved_out = []
        citations_out = []
        for r in retrieved:
            ch = r["chunk"]
            score = float(r["score"])
            retrieved_out.append(
                RetrievedChunk(
                    source=ch["source"],
                    chunk_id=int(ch["chunk_id"]),
                    text=ch["text"],
                    score=score,
                )
            )
            citations_out.append(Citation(source=ch["source"], chunk_id=int(ch["chunk_id"])))

        return QueryResponse(answer=answer, citations=citations_out, retrieved=retrieved_out)
    except RagError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")
