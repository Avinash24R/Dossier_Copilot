"""QA pairs -> chat-format train/val/test files for LoRA fine-tuning.

Input jsonl rows: {"question", "answer", "context", "doc_id"}
The split is BY DOCUMENT, so no document appears in both training and test.
Usage: python training/prepare_data.py qa.jsonl out_dir
"""
import hashlib, json, pathlib, re, sys

PII = re.compile(r"[\w.+-]+@[\w-]+\.\w+|\b\d{10}\b")
SYSTEM = "Answer only from the context and name the source. If it is not there, reply: NOT FOUND IN SOURCES."


def bucket(doc_id):
    h = int(hashlib.sha256(doc_id.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def prepare(rows):
    out, seen, dropped = {"train": [], "val": [], "test": []}, set(), 0
    for r in rows:
        values = [str(r.get(k, "")).strip() for k in ("question", "answer", "context", "doc_id")]
        q, a, ctx, doc = values
        key = (q.lower(), doc)
        if not all(values) or key in seen or PII.search(f"{q} {a} {ctx}"):
            dropped += 1          # incomplete, duplicate, or contains contact data
            continue
        seen.add(key)
        out[bucket(doc)].append({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context ({doc}):\n{ctx}\n\nQuestion: {q}"},
            {"role": "assistant", "content": a}]})
    return out, dropped


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    out, dropped = prepare(rows)
    dest = pathlib.Path(sys.argv[2]); dest.mkdir(parents=True, exist_ok=True)
    for name, items in out.items():
        (dest / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
        print(name, len(items))
    print("dropped", dropped)
