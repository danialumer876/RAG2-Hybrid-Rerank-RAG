"""
RAG 2 - Hybrid Retrieval RAG with Re-ranking (an "Advanced RAG" pipeline)
=========================================================================

Unlike RAG 1 (dense vectors only), this system combines two complementary
retrievers and then re-ranks the merged candidates:

  1. PROCESS  : load .md / .txt / .pdf files, clean them, keep markdown headings
  2. CHUNK    : structure-aware chunking - split on headings first, so every
                chunk belongs to one section, and prefix it with "Doc > Section"
  3. INDEX    : (a) sparse  BM25 inverted index (keyword / exact-term matching)
                (b) dense   Sentence-Transformer embeddings (semantic matching)
                both saved to ./index/
  4. RETRIEVE : run BM25 and dense search in parallel, merge the two ranked
                lists with Reciprocal Rank Fusion (RRF), then re-score the
                fused candidates with a cross-encoder re-ranker
  5. GENERATE : grounded prompt -> Groq LLM (if GROQ_API_KEY set) or a fully
                local extractive answer

Usage
-----
  python rag.py ingest
  python rag.py ask "your question" [--no-rerank] [--show-stages]
  python rag.py chat
  python rag.py demo
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_CHUNK = 700
STOPWORDS = set("""a an the and or of to in on for is are was were be been by with as at from that this
these those it its into than then which what who how why when where do does did can could should would
will about between over under not no only also more most such their there they them we you your our i""".split())


# ---------------------------------------------------------------------------
# 1 + 2. PROCESS and structure-aware CHUNK
# ---------------------------------------------------------------------------
def load_documents(folder: Path) -> list[dict]:
    docs = []
    for path in sorted(folder.glob("**/*")):
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        else:
            continue
        text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
        if text:
            docs.append({"source": path.name, "text": text})
    return docs


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading_path, body) pairs. Plain text -> one section."""
    sections, title, heading, buf = [], "", "", []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if buf:
                sections.append((" > ".join(x for x in (title, heading) if x), "\n".join(buf).strip()))
                buf = []
            if len(m.group(1)) == 1:
                title = m.group(2).strip()
                heading = ""
            else:
                heading = m.group(2).strip()
        else:
            buf.append(line)
    if buf:
        sections.append((" > ".join(x for x in (title, heading) if x), "\n".join(buf).strip()))
    return [(h, b) for h, b in sections if b]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def chunk_document(doc: dict) -> list[dict]:
    chunks = []
    for heading, body in split_sections(doc["text"]):
        pieces, cur = [], ""
        for sent in split_sentences(body):
            if cur and len(cur) + len(sent) > MAX_CHUNK:
                pieces.append(cur)
                cur = ""
            cur = f"{cur} {sent}".strip()
        if cur:
            pieces.append(cur)
        for piece in pieces:
            i = len(chunks)
            chunks.append({
                "id": f"{doc['source']}::{i}",
                "source": doc["source"],
                "section": heading,
                # the heading is prepended so both retrievers "see" the section context
                "text": f"{heading}: {piece}" if heading else piece,
            })
    return chunks


# ---------------------------------------------------------------------------
# 3a. Sparse index - BM25 (implemented from scratch, Okapi BM25)
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(doc) for doc in corpus]
        self.len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.len) / max(len(corpus), 1)
        df = Counter(term for doc in corpus for term in set(doc))
        n = len(corpus)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
            for term in query:
                if term in tf:
                    out[i] += self.idf[term] * tf[term] * (self.k1 + 1) / (tf[term] + norm)
        return out


# ---------------------------------------------------------------------------
# 3b. Dense index - sentence embeddings (normalised -> dot product = cosine)
# ---------------------------------------------------------------------------
_models: dict = {}


def embedder():
    if "emb" not in _models:
        from sentence_transformers import SentenceTransformer
        _models["emb"] = SentenceTransformer(EMBED_MODEL)
    return _models["emb"]


def reranker():
    if "rr" not in _models:
        from sentence_transformers import CrossEncoder
        _models["rr"] = CrossEncoder(RERANK_MODEL)
    return _models["rr"]


def embed(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def ingest() -> None:
    docs = load_documents(DATA_DIR)
    if not docs:
        sys.exit(f"No documents found in {DATA_DIR}")
    chunks = [c for d in docs for c in chunk_document(d)]
    print(f"[process] {len(docs)} documents loaded")
    print(f"[chunk]   {len(chunks)} structure-aware chunks (one section each, <= {MAX_CHUNK} chars)")
    INDEX_DIR.mkdir(exist_ok=True)
    bm25 = BM25([tokenize(c["text"]) for c in chunks])
    with open(INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"[index]   BM25 sparse index: {len(bm25.idf)} unique terms")
    np.save(INDEX_DIR / "vectors.npy", embed([c["text"] for c in chunks]))
    print(f"[index]   dense index: {len(chunks)} x {embedder().get_sentence_embedding_dimension()} vectors ({EMBED_MODEL})")
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, indent=1), encoding="utf-8")


def load_index():
    if not (INDEX_DIR / "chunks.json").exists():
        sys.exit("Index not found - run:  python rag.py ingest")
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    with open(INDEX_DIR / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    return chunks, bm25, np.load(INDEX_DIR / "vectors.npy")


# ---------------------------------------------------------------------------
# 4. RETRIEVE - hybrid search + RRF fusion + cross-encoder re-ranking
# ---------------------------------------------------------------------------
@dataclass
class Hit:
    chunk: dict
    score: float
    detail: str


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


def retrieve(question: str, top_k: int = 4, candidates: int = 10, rerank: bool = True,
             show_stages: bool = False) -> list[Hit]:
    chunks, bm25, vectors = load_index()

    sparse = bm25.scores(tokenize(question))
    sparse_rank = [i for i in np.argsort(-sparse)[:candidates] if sparse[i] > 0]
    dense = vectors @ embed([question])[0]
    dense_rank = list(np.argsort(-dense)[:candidates])

    fused = rrf([sparse_rank, dense_rank])
    pool = sorted(fused, key=fused.get, reverse=True)[:candidates]

    if show_stages:
        print("  BM25 top-3 :", [chunks[i]["id"] for i in sparse_rank[:3]])
        print("  Dense top-3:", [chunks[i]["id"] for i in dense_rank[:3]])
        print("  RRF  top-3 :", [chunks[i]["id"] for i in pool[:3]])

    if rerank:
        ce = reranker().predict([(question, chunks[i]["text"]) for i in pool])
        order = sorted(zip(pool, ce), key=lambda x: x[1], reverse=True)[:top_k]
        return [Hit(chunks[i], float(s), f"rerank={s:.2f} rrf={fused[i]:.4f}") for i, s in order]
    return [Hit(chunks[i], fused[i], f"rrf={fused[i]:.4f}") for i in pool[:top_k]]


# ---------------------------------------------------------------------------
# 5. GENERATE
# ---------------------------------------------------------------------------
PROMPT = """You are an expert assistant. Use ONLY the numbered context passages to answer.
Each passage starts with its id and section. Cite passage ids in square brackets.
If the passages do not contain the answer, reply "I don't know based on the documents."

{context}

Question: {question}
Answer:"""


def generate(question: str, hits: list[Hit]) -> tuple[str, str]:
    context = "\n\n".join(f"[{h.chunk['id']}] {h.chunk['text']}" for h in hits)
    if os.getenv("GROQ_API_KEY"):
        try:
            from groq import Groq
            resp = Groq(api_key=os.environ["GROQ_API_KEY"]).chat.completions.create(
                model=GROQ_MODEL, temperature=0.1,
                messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
            )
            return resp.choices[0].message.content.strip(), f"groq:{GROQ_MODEL}"
        except Exception as exc:
            print(f"  (Groq call failed: {exc}; using local extractive answer)")
    return extractive_answer(question, hits), "local-extractive"


def extractive_answer(question: str, hits: list[Hit], n: int = 3) -> str:
    """Offline fallback: re-rank individual sentences with the cross-encoder."""
    sents = [(s, h.chunk["id"]) for h in hits
             for s in split_sentences(h.chunk["text"].split(": ", 1)[-1]) if len(s) > 25]
    if not sents:
        return "I don't know based on the documents."
    scores = reranker().predict([(question, s) for s, _ in sents])
    ranked = sorted(zip(sents, scores), key=lambda x: x[1], reverse=True)
    # keep the best sentence, plus any others the cross-encoder judges relevant (logit > 0)
    best = [ranked[0]] + [x for x in ranked[1:n] if x[1] > 0]
    return " ".join(f"{s} [{cid}]" for (s, cid), _ in best)


def ask(question: str, rerank: bool = True, show_stages: bool = True) -> None:
    print(f"\nQ: {question}")
    hits = retrieve(question, rerank=rerank, show_stages=show_stages)
    print("Final context:")
    for h in hits:
        print(f"  {h.detail:<28} {h.chunk['id']:<34} [{h.chunk['section']}]")
    answer, mode = generate(question, hits)
    print(f"\nAnswer ({mode}):\n{answer}\n" + "-" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid BM25 + dense RAG with re-ranking")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    p_ask = sub.add_parser("ask")
    p_ask.add_argument("question")
    p_ask.add_argument("--no-rerank", action="store_true")
    p_ask.add_argument("--show-stages", action="store_true")
    sub.add_parser("chat")
    sub.add_parser("demo")
    args = parser.parse_args()

    if args.cmd == "ingest":
        ingest()
    elif args.cmd == "ask":
        ask(args.question, rerank=not args.no_rerank, show_stages=args.show_stages)
    elif args.cmd == "demo":
        for q in (BASE_DIR / "demo_questions.txt").read_text(encoding="utf-8").splitlines():
            if q.strip():
                ask(q.strip())
    else:
        print("Type a question (empty line to quit).")
        while (q := input("> ").strip()):
            ask(q)


if __name__ == "__main__":
    main()
