from __future__ import annotations

import os
from typing import List

from app.config import DEMO_MODE, OPENAI_API_KEY, OPENAI_MODEL, DATA_DIR, INDEX_PATH
from app.indexer import build_index, save_index, load_index, query_index


class RagError(RuntimeError):
    pass


class RagEngine:
    def __init__(self) -> None:
        self.demo_mode = DEMO_MODE
        self.model = OPENAI_MODEL
        self.client = None

        if not self.demo_mode:
            if not OPENAI_API_KEY:
                raise RagError("Missing OPENAI_API_KEY with DEMO_MODE=false.")
            from openai import OpenAI
            self.client = OpenAI(api_key=OPENAI_API_KEY)

        if os.path.exists(INDEX_PATH):
            self.index = load_index(INDEX_PATH)
        else:
            self.index = {"n_chunks": 0, "doc_freq": {}, "chunks": []}

    def reindex(self) -> int:
        idx = build_index(DATA_DIR)
        save_index(idx, INDEX_PATH)
        self.index = idx
        return int(idx["n_chunks"])

    def retrieve(self, question: str, top_k: int) -> List[dict]:
        hits = query_index(self.index, question, top_k=top_k)
        return [{"chunk": ch, "score": score} for ch, score in hits]

    def _demo_answer(self, question: str, retrieved: List[dict]) -> str:
        if not retrieved:
            return "No documents indexed yet. Add .txt/.md files into /data and call POST /reindex."

        lines = ["(DEMO_MODE) Retrieved passages with citations:"]
        for r in retrieved:
            ch = r["chunk"]
            cid = ch["chunk_id"]
            src = ch["source"]
            snippet = ch["text"][:220].strip()
            lines.append(f"- [{src}:{cid}] {snippet}...")

        lines.append("")
        lines.append("Suggested answer:")
        lines.append("The citations above contain the relevant info. Switch DEMO_MODE=false for LLM synthesis (requires OpenAI quota).")
        return "\n".join(lines)

    def _openai_answer(self, question: str, retrieved: List[dict]) -> str:
        if not self.client:
            raise RagError("OpenAI client not initialized.")

        context_lines = []
        for r in retrieved:
            ch = r["chunk"]
            context_lines.append(f"[{ch['source']}:{ch['chunk_id']}]\n{ch['text']}\n")

        prompt = f"""
Answer the user's question using ONLY the provided context.
If the context is insufficient, say so.
When you use information, cite it like [source:chunk_id].

Question:
{question}

Context:
{''.join(context_lines)}
""".strip()

        try:
            resp = self.client.responses.create(
                model=self.model,
                input=prompt,
                temperature=0.2,
            )
            return resp.output_text
        except Exception as e:
            raise RagError(f"OpenAI request failed: {e}")

    def answer(self, question: str, top_k: int) -> tuple[str, List[dict]]:
        retrieved = self.retrieve(question, top_k=top_k)
        if self.demo_mode:
            return self._demo_answer(question, retrieved), retrieved
        return self._openai_answer(question, retrieved), retrieved
