import csv
import re
from collections import defaultdict
from retrieve import (BM25Retriever, DenseRetriever, HybridRetriever,
                      RerankRetriever, load_chunks)
def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def first_hit_rank(results, quote):
    q = norm(quote)
    for rank, chunk in enumerate(results, start=1):
        if q in norm(chunk["text"]):
            return rank
    return None


def evaluate(retriever, golden, k=10):
    outcomes = []
    for row in golden:
        results = retriever.search(row["question"], k)
        outcomes.append((row["type"], first_hit_rank(results, row["gold_quote"])))
    return outcomes


def report(name, outcomes):
    def recall(cutoff, subset):
        return sum(1 for _, r in subset if r and r <= cutoff) / len(subset)

    mrr = sum(1 / r for _, r in outcomes if r) / len(outcomes)
    print(f"{name}: R@1={recall(1, outcomes):.2f}  R@5={recall(5, outcomes):.2f}  "
          f"R@10={recall(10, outcomes):.2f}  MRR={mrr:.2f}  (n={len(outcomes)})")
    by_type = defaultdict(list)
    for t, r in outcomes:
        by_type[t].append((t, r))
    for t, subset in sorted(by_type.items()):
        print(f"    {t}: R@5={recall(5, subset):.2f}  (n={len(subset)})")

def show_failures(retriever, hybrid, golden, outcomes, cutoff=5):
    for row, (_, rank) in zip(golden, outcomes):
        if rank is None or rank > cutoff:
            pool_rank = first_hit_rank(hybrid.search(row["question"], 30), row["gold_quote"])
            print(f"\n{row['id']} ({row['type']})  final rank={rank}  rank in hybrid top-30={pool_rank}")
            print("Q:", row["question"])
            print("GOLD:", row["file"], "p", row["page"], "|", row["gold_quote"][:150])
            for c in retriever.search(row["question"], 2):
                print("GOT :", c["file"], "p", c["page"], "|", c["text"][:200])

if __name__ == "__main__":
    with open("data/golden.csv", newline="", encoding="utf-8-sig") as f:
        golden = list(csv.DictReader(f))
    chunks = load_chunks()
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks)
    hybrid = HybridRetriever([bm25, dense])
    rerank = RerankRetriever(hybrid)
    results = {}
    for name, r in [("bm25", bm25), ("dense", dense), ("hybrid", hybrid), ("hybrid+rerank", rerank)]:
        results[name] = evaluate(r, golden)
        report(name, results[name])
    show_failures(rerank, hybrid, golden, results["hybrid+rerank"])
