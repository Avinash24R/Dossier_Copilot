"""Retrieval evaluation on a QA set (jsonl: question, device, doc).
Usage: python -m copilot.evaluate data/chunks.jsonl demo/qa.jsonl
"""
import json, sys
from .retrieve import Index


def evaluate(index, qa, k, scope):
    hits = leaked = total = 0
    for q in qa:
        found = index.search(q["question"], k=k, scope=scope)
        hits += any((c["device"], c["doc"]) == (q["device"], q["doc"]) for c in found)
        leaked += sum(c["device"] != q["device"] for c in found)
        total += len(found)
    return hits / len(qa), leaked / max(total, 1)


if __name__ == "__main__":
    index = Index(sys.argv[1])
    qa = [json.loads(l) for l in open(sys.argv[2])]
    print(f"{len(qa)} questions, {len(index.chunks)} chunks")
    for name, scope in (("plain BM25", False), ("device-scoped", True)):
        for k in (1, 4):
            hit, leak = evaluate(index, qa, k, scope)
            print(f"{name:14s} correct doc in top {k}: {hit:6.1%} | sources from the wrong product: {leak:.1%}")
