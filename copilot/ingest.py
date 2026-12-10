"""PDF -> page-level chunks with provenance. Resumable and de-duplicated, so it
can be run again over a large archive without redoing finished files.

Layout expected: <root>/<device>/<doc_type>.pdf
Usage: python -m copilot.ingest demo/corpus data/chunks.jsonl
"""
import hashlib, json, pathlib, sys
from pypdf import PdfReader

MAX_WORDS, OVERLAP = 180, 30


def split(text):
    words = text.split()
    step = MAX_WORDS - OVERLAP
    for i in range(0, max(len(words) - OVERLAP, 1), step):
        yield " ".join(words[i:i + MAX_WORDS])


def ingest(root, out):
    root, out = pathlib.Path(root), pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if out.exists():
        seen = {json.loads(l)["sha"] for l in out.read_text().splitlines()}
    needs_ocr, failed, added = [], [], 0
    with out.open("a") as f:
        for pdf in sorted(root.rglob("*.pdf")):
            sha = hashlib.sha256(pdf.read_bytes()).hexdigest()[:16]
            if sha in seen:
                continue
            seen.add(sha)
            try:
                pages = [p.extract_text() or "" for p in PdfReader(pdf).pages]
            except Exception as e:           # one bad file must not stop the run
                failed.append(f"{pdf}: {e}")
                continue
            for n, text in enumerate(pages, 1):
                if len(text.strip()) < 40:   # scanned page: queue for OCR
                    needs_ocr.append(f"{pdf}#p{n}")
                    continue
                for j, chunk in enumerate(split(text)):
                    f.write(json.dumps({
                        "id": f"{sha}-p{n}-{j}", "sha": sha,
                        "device": pdf.parent.name, "doc": pdf.stem,
                        "page": n, "text": chunk}) + "\n")
                    added += 1
    return added, needs_ocr, failed


if __name__ == "__main__":
    added, ocr, failed = ingest(sys.argv[1], sys.argv[2])
    print(f"chunks added: {added} | pages needing OCR: {len(ocr)} | failed files: {len(failed)}")
    for line in ocr + failed:
        print("  ", line)
