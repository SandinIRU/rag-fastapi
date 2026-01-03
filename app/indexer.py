from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


_WORD_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a","an","the","and","or","but","if","to","of","in","on","for","with","as","at",
    "from","by","is","are","was","were","be","been","it","this","that","these","those",
    "we","you","i","they","he","she","them","our","your"
}


def tokenize(text: str) -> List[str]:
    toks = [t.group(0) for t in _WORD_RE.finditer(text.lower())]
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


def chunk_text(text: str, chunk_chars: int = 800, overlap: int = 150) -> List[str]:
    text = " ".join(text.split())
    chunks: List[str] = []
    i = 0
    while i < len(text):
        chunk = text[i:i + chunk_chars]
        chunks.append(chunk)
        i += max(1, chunk_chars - overlap)
    return chunks


@dataclass
class Chunk:
    source: str
    chunk_id: int
    text: str
    tf: Dict[str, float]


def _tf(tokens: List[str]) -> Dict[str, float]:
    freq: Dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    total = float(sum(freq.values()) or 1)
    return {t: c / total for t, c in freq.items()}


def build_index(data_dir: str) -> dict:
    chunks: List[Chunk] = []
    doc_freq: Dict[str, int] = {}
    chunk_id = 0

    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)

    for fname in sorted(os.listdir(data_dir)):
        if not (fname.endswith(".txt") or fname.endswith(".md")):
            continue
        path = os.path.join(data_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        for part in chunk_text(content):
            tokens = tokenize(part)
            tf = _tf(tokens)

            seen = set(tf.keys())
            for t in seen:
                doc_freq[t] = doc_freq.get(t, 0) + 1

            chunks.append(Chunk(source=fname, chunk_id=chunk_id, text=part, tf=tf))
            chunk_id += 1

    return {
        "n_chunks": len(chunks),
        "doc_freq": doc_freq,
        "chunks": [
            {"source": c.source, "chunk_id": c.chunk_id, "text": c.text, "tf": c.tf}
            for c in chunks
        ]
    }


def save_index(index: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)


def load_index(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _idf(n_chunks: int, df: int) -> float:
    return math.log((n_chunks + 1) / (df + 1)) + 1.0


def _vector_norm(vec: Dict[str, float]) -> float:
    return math.sqrt(sum(v * v for v in vec.values())) or 1.0


def query_index(index: dict, question: str, top_k: int = 5) -> List[Tuple[dict, float]]:
    n = int(index.get("n_chunks", 0))
    if n == 0:
        return []

    df = index["doc_freq"]
    q_tokens = tokenize(question)
    q_tf = _tf(q_tokens)

    q_vec: Dict[str, float] = {t: tfv * _idf(n, df.get(t, 0)) for t, tfv in q_tf.items()}
    q_norm = _vector_norm(q_vec)

    scored: List[Tuple[dict, float]] = []
    for ch in index["chunks"]:
        ch_tf: Dict[str, float] = ch["tf"]

        dot = 0.0
        ch_vec_norm_sq = 0.0
        for t, tfv in ch_tf.items():
            w = tfv * _idf(n, df.get(t, 0))
            ch_vec_norm_sq += w * w
            if t in q_vec:
                dot += w * q_vec[t]

        ch_norm = math.sqrt(ch_vec_norm_sq) or 1.0
        score = dot / (q_norm * ch_norm)
        if score > 0:
            scored.append((ch, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
