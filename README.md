# RAG 2: Hybrid Retrieval RAG with Re-ranking (Advanced RAG)

**Author:** Muhammad Danial Umer (Roll No. MSDS26063)

This is an Advanced RAG pipeline that combines **sparse keyword search (BM25)** with **dense semantic search (embeddings)**. It merges the two result lists with **Reciprocal Rank Fusion (RRF)**, then re-scores the candidates with a **cross-encoder re-ranker** before generating an answer.

By default it runs **fully locally and offline**. An optional Groq LLM can write the answer instead.

## Approach

```
data/*.md|txt|pdf
   │ 1. PROCESS   load + normalise text, keep markdown structure
   │ 2. CHUNK     structure-aware: split by heading → one section per chunk (≤700 chars),
   │              each chunk prefixed with "Document > Section" for context
   │ 3. INDEX     (a) BM25 inverted index (Okapi BM25, k1=1.5, b=0.75; implemented from scratch)
   │              (b) dense index: all-MiniLM-L6-v2 vectors (numpy matrix)
   ▼
question ─┬─► BM25 top-10 ───────┐
          └─► Dense top-10 ──────┴─► 4a. RRF fusion  score = Σ 1/(60 + rank)
                                      4b. Cross-encoder re-rank (ms-marco-MiniLM-L-6-v2)
                                          reads (question, chunk) pairs → keep top-4
                                  5. GENERATE  grounded prompt → Groq LLM, or
                                     offline: cross-encoder picks the best sentences
```

| Stage | Implementation in `rag.py` |
|---|---|
| Processing | `load_documents()` |
| Chunking | `split_sections()`, `chunk_document()` |
| Sparse index | the `BM25` class: its own tokenizer, stop-word list, IDF, and length normalisation |
| Dense index | `embed()`. Normalised vectors saved to `index/vectors.npy` |
| Fusion | `rrf()`. Uses ranks only, so the BM25 and cosine score scales don't need to match |
| Re-ranking | `reranker()`. A `sentence_transformers.CrossEncoder` model |
| Generation | `generate()` / `extractive_answer()` |

Run `python rag.py ask "<question>" --show-stages` to print the top results from **each stage** (BM25, dense, and RRF). This shows how the fusion and the re-ranker change the ranking. Use `--no-rerank` to turn the cross-encoder off.

## Why it is different from RAG 1
| | RAG 1 (Dense) | RAG 2 (Hybrid + Re-rank) |
|---|---|---|
| Chunking | Fixed size with overlap | Structure-aware, by heading |
| Retrieval | Dense vectors only | BM25 + dense, fused with RRF |
| Post-retrieval | None | Cross-encoder re-ranking |
| Exact terms (e.g. "CdTe", "LFP") | Can miss them | Matched by BM25 |
| Storage | ChromaDB | BM25 pickle + numpy matrix |

On the same questions, RAG 2 answered *"Which storage technology is best for seasonal storage?"* with the green-hydrogen sentence. RAG 1 returned generic storage text for that question. See `demo_output.txt` in both projects.

## Dependencies
- Python 3.10+
- `sentence-transformers` (bi-encoder and cross-encoder)
- `numpy`
- `pypdf`
- `python-dotenv`
- `groq` (optional)

On the first run, two small models (~90 MB each) download from Hugging Face. After that, everything runs offline.

## Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # optional: add GROQ_API_KEY
```

## Run
```powershell
python rag.py ingest
python rag.py ask "What is CdTe and how efficient is it?" --show-stages
python rag.py demo
python rag.py chat
```

### Example output
```
[process] 6 documents loaded
[chunk]   26 structure-aware chunks (one section each, <= 700 chars)
[index]   BM25 sparse index: 556 unique terms
[index]   dense index: 26 x 384 vectors (sentence-transformers/all-MiniLM-L6-v2)

Q: How do governments encourage renewable energy?
  BM25 top-3 : ['05_grid_and_policy.md::2', '03_energy_storage.md::3', '05_grid_and_policy.md::1']
  Dense top-3: ['05_grid_and_policy.md::2', '05_grid_and_policy.md::1', '04_hydropower_geothermal.md::0']
  RRF  top-3 : ['05_grid_and_policy.md::2', '05_grid_and_policy.md::1', '04_hydropower_geothermal.md::0']
Final context:
  rerank=2.56 rrf=0.0328   05_grid_and_policy.md::2   [Electricity Grids and Energy Policy > Policy instruments]
Answer (local-extractive):
Governments use several instruments to accelerate clean energy: - Feed-in tariffs guarantee ... [05_grid_and_policy.md::2]
```
