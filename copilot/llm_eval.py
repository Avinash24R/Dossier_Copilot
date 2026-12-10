"""Scores a REAL model through your gateway on the QA set.

  export GATEWAY_URL=https://your-domain   GATEWAY_API_KEY=...   ANSWER_MODEL=...
  python -m copilot.llm_eval data/chunks.jsonl demo/qa.jsonl [how_many]

Writes data/llm_results.jsonl so every answer can be read by hand.
Run it again with another ANSWER_MODEL (e.g. a fine-tuned one) to compare.
"""
import json, os, re, sys, time, urllib.error, urllib.request
from .answer import build_request, headers
from .retrieve import Index
from .verify import verify


def score(item, text, sources):
    """expected=None marks a question the documents cannot answer."""
    status = verify(text, sources)["status"]
    if item["expected"] is None:
        return {"status": status, "abstained_correctly": status == "abstained"}
    correct = bool(re.search(rf"\b{re.escape(item['expected'])}\b", text, re.I))
    cited = [int(n) for n in re.findall(r"S(\d+)", " ".join(re.findall(r"\[[^\]]*\]", text)))]
    right_doc = any(1 <= n <= len(sources) and
                    (sources[n - 1]["device"], sources[n - 1]["doc"]) == (item["device"], item["doc"])
                    for n in cited)
    return {"status": status, "correct": correct, "right_citation": right_doc}


def call(url, key, body, version):
    h = {**headers(key, version), "x-cache-mode": "bypass"}   # measure the model, not the cache
    for attempt in range(5):
        try:
            req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), h)
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < 4:          # rate limited or busy
                time.sleep(int(e.headers.get("Retry-After") or 5))
                continue
            sys.exit(f"HTTP {e.code} from gateway: {e.read().decode()[:300]}")


def main(chunks, qa_path, limit=None):
    try:
        url, key, model = (os.environ[n] for n in ("GATEWAY_URL", "GATEWAY_API_KEY", "ANSWER_MODEL"))
    except KeyError as e:
        sys.exit(f"set the environment variable {e}")
    index = Index(chunks)
    qa = [json.loads(l) for l in open(qa_path)]
    # one unanswerable question per device: the documents contain no prices
    qa += [{"question": f"What is the sales price of {d}?", "device": d, "doc": None, "expected": None}
           for d in sorted(index.devices)]
    if limit:
        qa = qa[::max(len(qa) // int(limit), 1)][:int(limit)]
    rows = []
    with open("data/llm_results.jsonl", "w") as out:
        for item in qa:
            sources = index.search(item["question"])
            text = call(url.rstrip("/"), key, build_request(item["question"], sources, model), index.version)
            rows.append(score(item, text, sources))
            out.write(json.dumps({**item, "answer": text, **rows[-1]}) + "\n")
    print(f"model: {model} | questions: {len(rows)}")
    for field in ("correct", "right_citation", "abstained_correctly"):
        values = [r[field] for r in rows if field in r]
        if values:
            print(f"{field:20s} {sum(values)}/{len(values)}")
    print(f"{'flagged for review':20s} {sum(r['status'] == 'unverified' for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
