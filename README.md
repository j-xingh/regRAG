# RegRAG

Retrieval over Indian banking regulation, with a measured comparison of search methods.

RegRAG indexes RBI Master Directions for commercial banks and finds the passage that answers a question. The point of the project is not a chatbot. It is an evaluation: which retrieval method finds the right passage most often on a hand-checked question set, and where does each one fail?

**Status:** retrieval and evaluation are done. Answer generation with verified citations is the next step and is not in this repo yet.

## Results

67 questions, each with the exact sentence that answers it. A search counts as a hit when one of the top-k returned chunks contains that sentence.

| Method | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| BM25 (keyword) | 0.54 | 0.78 | 0.87 | 0.63 |
| Dense (bge-small-en-v1.5) | 0.48 | 0.73 | 0.88 | 0.60 |
| Hybrid (BM25 + dense, RRF) | 0.57 | 0.84 | 0.91 | 0.69 |
| Hybrid + reranker (bge-reranker-base) | **0.69** | **0.91** | **0.94** | **0.79** |

- With 67 questions, one question is worth about 1.5 points. Treat gaps of a few points as noise. The reranker's gain (R@5 +7 over hybrid, MRR +10) shows up at every cutoff and in every question type, so it is the one I trust most.
- By type (R@5, final method): lookup 0.89 (n=44), numeric 0.95 (n=20), table 1.00 (n=3). The table group is too small to mean anything.

## How it works

1. **Corpus:** 26 PDFs, about 1,500 pages. Mostly RBI Master Directions for Commercial Banks (2025-26), plus a few short older RBI circulars that no evaluation question uses.
2. **Chunking:** page text is cleaned (repeated headers and footers removed, garbled Hindi text dropped), then cut into windows of 180 words with 30 words of overlap. Chunks never cross a page boundary, so every chunk keeps its page number. Result: 3,007 chunks.
3. **BM25:** keyword scoring with `rank-bm25`.
4. **Dense:** `BAAI/bge-small-en-v1.5` embeddings, cosine similarity.
5. **Hybrid:** the BM25 and dense top-50 lists merged with Reciprocal Rank Fusion (k = 60).
6. **Reranker:** `BAAI/bge-reranker-base` cross-encoder re-scores the hybrid top-30.

## Evaluation set

`data/golden.csv`: 67 questions (44 lookup, 20 numeric, 3 table) drawn from random chunks across 20 documents. The questions were drafted with an AI model from randomly sampled chunks. Every quote was checked programmatically to exist verbatim on the cited page, and I spot-checked a sample of the question and quote pairs by hand. Scoring is by quote match, not chunk ID, so results do not change if chunking changes.

## Where it fails

The best method misses 6 of 67 questions in the top 5.

**Retrieval misses (3):** hybrid never found the chunk. All three are wording gaps: the question says "loan secured against a term deposit" while the source says "advances against term deposits", or spells out "liquidity coverage ratio" while the source says "LCR". Query expansion or abbreviation handling is the obvious next experiment.

**Ranking misses (3):** hybrid found the chunk but the reranker placed it lower, preferring a sibling paragraph or a disclosure table that shares the same words. In one case (AFS-reserve accounting) the reranker moved the right chunk from rank 4 to rank 7.

One of the six is partly a flaw in the test: the same rule is stated in two documents, but the quote match only accepts one of them. True recall is probably slightly higher than reported.

## Limitations

- 67 questions is small. Differences of a few points between methods are not reliable.
- The questions were AI-drafted from the source text, so some share wording with their answers. This likely favours BM25 and makes keyword search look better than it would on real user questions.
- Only 3 questions involve tables, which extract poorly from these PDFs. Table handling is effectively untested.
- Document status (in force vs withdrawn) is not modelled or evaluated.
- No answer generation or citation checking yet.

## Run it

```
pip install rank-bm25 sentence-transformers pymupdf numpy
```

PDFs are not included. Download the RBI Master Directions from rbi.org.in, put them in `data/pdfs/`, and list them in `data/metadata.csv` (columns: `file,title,date,status,source_url`).

```
python src/regrag/ingest.py     # PDFs -> data/chunks.jsonl
python src/regrag/eval.py       # runs all four methods, prints results and failures
```

The first run downloads the models (about 1.3 GB) and builds the embeddings, which takes several minutes on CPU. Embeddings are cached in `data/embeddings.npy`. Delete that file if you rebuild the chunks.
