from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question")
    top_k: int = Field(5, ge=1, le=10, description="How many chunks to retrieve")


class Citation(BaseModel):
    source: str
    chunk_id: int


class RetrievedChunk(BaseModel):
    source: str
    chunk_id: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieved: List[RetrievedChunk]


class ReindexResponse(BaseModel):
    ok: bool
    chunks_indexed: int
