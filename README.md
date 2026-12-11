# Dossier Copilot

Cited, checked answers over medical-device technical documentation. Runs on top of
[AI Gateway](https://github.com/Avinash24R/AI_Gateway). All demo data is fictional.

```
PDFs -> ingest (page provenance, OCR queue, resumable) -> device-scoped retrieval
     -> model via AI Gateway -> checks (citations, numbers) -> human reviewer
PDFs -> cross-document consistency check -> list of contradictions
QA set -> split by document -> LoRA fine-tuning
```

**Design choice:** retrieval supplies the facts; fine-tuning is for terminology, answer format and
knowing when to say "not found". Documents and rules change; fine-tuned weights do not follow them.

## Real documents, real model
```bash
export GW_URL=https://your-gateway GW_KEY=your-gateway-key
bash run.sh
```
Downloads four public FDA 510(k) summaries, checks the expected answers against their text, then scores the
model through your gateway. Report: `data/real/results.md`.

## Run
```bash
pip install -r requirements.txt
python demo/make_corpus.py
python -m copilot.ingest demo/corpus data/chunks.jsonl
python -m copilot.evaluate data/chunks.jsonl demo/qa.jsonl
python -m copilot.consistency data/chunks.jsonl
python -m unittest tests.test_all
# with the gateway running (CACHE_POLICY=tirac) and Ollama behind it:
GATEWAY_API_KEY=... python -m copilot.answer data/chunks.jsonl "How is DX-105 sterilized?"
```

## Test with a real model
```bash
export GATEWAY_URL=https://your-domain GATEWAY_API_KEY=your-key ANSWER_MODEL=your-model
python -m copilot.llm_eval data/chunks.jsonl demo/qa.jsonl 10   # small run first
python -m copilot.llm_eval data/chunks.jsonl demo/qa.jsonl      # all 72 questions
```

## Measured (12 fictional devices, 48 chunks, 60 questions)
| | plain BM25 | device-scoped |
|---|---|---|
| Correct document in top 4 | 100% | 100% |
| Correct document in top 1 | 80% | 80% |
| Retrieved sources from the wrong product (top 4) | 30% | **0%** |

Checked against the real gateway with its **mock** model: requests accepted, exact-only caching applied,
repeat served from cache, changed document version missed the cache, uncited mock answer flagged
`unverified`. The 3 planted shelf-life contradictions are found; this shows the check works on these
templates, not its accuracy on real files.

## Not done yet
- No real model has been run; answer quality is unmeasured. The training script has not been executed.
- Fictional, tiny, templated corpus. The BM25 index is in memory: millions of PDFs need a search
  engine (OpenSearch or pgvector), parallel ingestion and an OCR worker.
- Tables and scans need layout-aware parsing.
- The number check cannot tell whether a number is used correctly. A reviewer signs off every answer.
- No client-level access control in retrieval. Do not mix clients' documents in one index.
- Device scoping relies on the device name appearing in the question.

## Business estimate
`python roi.py`. Assumptions, not Maven data: 20% margin, staff cost 60% of revenue, 40% of staff time on
document work, AI running cost 1% of revenue.

| Time saved on document work | Estimated profit increase |
|---|---|
| 10% | +7% |
| 25% | +25% |
| 35% | +37% |

This holds only if freed hours become extra billable work or lower cost. Validate with a 4-week pilot:
time the same tasks with and without the tool, and count errors found by reviewers.
