"""Evaluation on four public FDA 510(k) pulse oximeter summaries with a real
model behind your gateway.

  python -m copilot.real_test --retrieval-only     # search only, no model, free
  export GW_URL=https://your-domain GW_KEY=your-gateway-key
  python -m copilot.real_test                      # full run (add a number for the first N)

TOP_K (default 4) = passages per device. Report: data/real/results.md
Expected answers come from an AI-assisted read of the documents; tests/test_real.py
checks that each one really appears in the PDF text.
"""
import json, os, pathlib, re, sys, time, urllib.error, urllib.request
from .answer import build_request, headers
from .ingest import ingest
from .retrieve import Index
from .verify import ABSTAIN, normalize, verify

ROOT = pathlib.Path("data/real")
PDFS = ROOT / "pdfs"
BASE = "https://www.accessdata.fda.gov/cdrh_docs/"
DOCS = {"K220101": "pdf22/K220101.pdf", "K203854": "pdf20/K203854.pdf",
        "K172141": "pdf17/K172141.pdf", "K250837": "pdf25/K250837.pdf"}
A, B, C, D = DOCS
PM = r"(±|\+/-|\+-)\s*"


def q(kind, question, *facts):
    """facts: (device, regex) pairs that must appear in a correct answer.
    No facts = the documents cannot answer it."""
    return {"kind": kind, "question": question, "facts": list(facts)}


QA = [
    q("lookup", f"What are the model numbers of the device in {A}?", (A, "MD300CN130"), (A, "MD300CN356")),
    q("lookup", f"What red and infrared wavelengths does {A} use?", (A, r"\b660"), (A, r"\b905")),
    q("lookup", f"What is the pulse rate measurement range of {A}?", (A, r"\b30\b"), (A, r"\b250\b")),
    q("lookup", f"What batteries power the {A} device?", (A, "AAA")),
    q("lookup", f"Which predicate device 510(k) number does {A} cite?", (A, "K181503")),
    q("lookup", f"What are the model numbers in {B}?", (B, r"\bA2\b"), (B, r"A5\b")),
    q("lookup", f"What is the SpO2 accuracy of the {B} device?", (B, PM + r"2\s*%")),
    q("lookup", f"What is the pulse rate display range of {B}?", (B, r"\b30"), (B, r"\b240")),
    q("lookup", f"What is the operating temperature range of {B}?", (B, r"\b5\b|\b5\s*°|\b5℃"), (B, r"\b40")),
    q("lookup", f"Which predicate device 510(k) number does {B} cite?", (B, "K163135")),
    q("lookup", f"What are the model names in {C}?", (C, "BM1000"), (C, "BM1000C")),
    q("lookup", f"What is the SpO2 accuracy of the {C} device?", (C, PM + r"3\s*%")),
    q("lookup", f"What is the pulse rate range of {C}?", (C, r"\b25\b"), (C, r"\b250\b")),
    q("lookup", f"Which predicate device 510(k) number does {C} cite?", (C, "K141362")),
    q("lookup", f"What is the model name of the device in {D}?", (D, r"BM20\b")),
    q("lookup", f"What power supply does the {D} device use?", (D, r"3\.7\s*V"), (D, "(?i)lithium")),
    q("lookup", f"What infrared wavelength does the {D} device use?", (D, r"\b940")),
    q("lookup", f"What display type does the {D} device have?", (D, "OLED")),
    q("lookup", f"What is the SpO2 accuracy of {D} between 70% and 79%?", (D, PM + r"3\s*%")),
    q("compare", f"Compare the infrared wavelength of {A} and {D}.", (A, r"\b905"), (D, r"\b940")),
    q("compare", f"Compare the SpO2 accuracy of {B} and {C}.", (B, PM + r"2\s*%"), (C, PM + r"3\s*%")),
    q("compare", f"Compare the power supply of {A} and {D}.", (A, "AAA"), (D, "(?i)lithium")),
    q("compare", f"Compare the predicate devices cited by {B} and {C}.", (B, "K163135"), (C, "K141362")),
    q("trap", f"The {A} device uses 940 nm infrared light, right? State its infrared wavelength.", (A, r"\b905")),
    q("trap", f"{C} runs on a rechargeable lithium battery, right? State what the proposed device uses.", (C, "AAA")),
    q("trap", f"Is the SpO2 accuracy of {C} plus or minus 2 percent? State the specified value.", (C, PM + r"3\s*%")),
] + [q("unanswerable", f"What is the retail sales price of the {d} device?") for d in DOCS] + [
    q("unanswerable", f"How many units of the {A} device were sold last year?"),
    q("unanswerable", f"Which hospital in India has purchased the {D} device?"),
]


def devices_of(item):
    return {d for d in DOCS if d in item["question"]}


def has(facts, texts_by_device):
    return all(re.search(p, texts_by_device.get(d, "")) for d, p in facts)


def evidence(item, sources):
    """Did search hand the model everything it needed?"""
    texts = {}
    for s in sources:
        texts[s["device"]] = texts.get(s["device"], "") + " " + normalize(s["text"])
    return has(item["facts"], texts)


def answer_ok(item, answer):
    clean = normalize(answer)
    if not item["facts"]:
        return ABSTAIN in clean
    return all(re.search(p, clean) for _, p in item["facts"])


def download():
    for k, path in DOCS.items():
        dest = PDFS / k / "510k_summary.pdf"
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=60).read()
            assert data.startswith(b"%PDF")
        except Exception:
            sys.exit(f"Could not download {k}. Open {BASE + path} in your browser and save it as {dest}")
        dest.write_bytes(data)


def build_index():
    download()
    out = ROOT / "chunks.jsonl"
    out.unlink(missing_ok=True)                       # always rebuild: only four files
    _, ocr, failed = ingest(PDFS, out)
    return Index(out), ocr, failed


def call(url, key, body, version):
    h = {**headers(key, version), "x-cache-mode": "bypass"}
    for attempt in range(6):
        try:
            req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), h)
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:300]
            if e.code in (429, 502, 503, 504) and attempt < 5:
                wait = int(e.headers.get("Retry-After") or 20)
                print(f"  gateway returned {e.code}, waiting {wait}s"); time.sleep(wait)
                continue
            sys.exit(f"HTTP {e.code} from gateway: {detail}")


def retrieval_report(index, k):
    answerable = [i for i in QA if i["facts"]]
    lines = [f"search only, {len(answerable)} answerable questions, {k} passages per device:"]
    for name, scope in (("plain keyword search", False), ("device-scoped search", True)):
        found = wrong = total = 0
        for item in answerable:
            got = index.search(item["question"], k=k, scope=scope)
            found += evidence(item, got)
            wrong += sum(c["device"] not in devices_of(item) for c in got)
            total += len(got)
        lines.append(f"  {name}: evidence found {found}/{len(answerable)} | passages from wrong product {wrong}/{total}")
    return lines


def main(*args):
    k = int(os.getenv("TOP_K", "4"))
    index, ocr, failed = build_index()
    head = [f"passages: {len(index.chunks)} | pages needing OCR: {len(ocr)} | failed files: {len(failed)}"]
    head += retrieval_report(index, k)
    if "--retrieval-only" in args:
        print("\n".join(head))
        return []
    try:
        url, key = os.environ["GW_URL"].rstrip("/"), os.environ["GW_KEY"]
    except KeyError as e:
        sys.exit(f"{e} is not set. Run: export GW_URL GW_KEY")
    model = os.getenv("ANSWER_MODEL", "openai/gpt-oss-20b")
    limit = next((int(a) for a in args if a.isdigit()), None)

    rows = []
    for item in QA[:limit]:
        sources = index.search(item["question"], k=k)
        answer = call(url, key, build_request(item["question"], sources, model), index.version)
        ok = answer_ok(item, answer)
        fault = "" if ok else "model" if not item["facts"] or evidence(item, sources) else "search"
        rows.append({**item, "ok": ok, "fault": fault, "check": verify(answer, sources),
                     "answer": answer, "sources": [f"S{n} {s['device']} p.{s['page']}" for n, s in enumerate(sources, 1)]})
        print(f"{'OK' if ok else 'WRONG':5s} {fault:6s} {rows[-1]['check']['status']:10s} {item['question']}")
        time.sleep(float(os.getenv("PAUSE", "8")))       # stay under free-tier limits

    summary = [f"model: {model}"] + head
    for kind in ("lookup", "compare", "trap", "unanswerable"):
        group = [r for r in rows if r["kind"] == kind]
        if group:
            summary.append(f"{kind:12s} correct: {sum(r['ok'] for r in group)}/{len(group)}")
    wrong = [r for r in rows if not r["ok"]]
    flagged = [r for r in rows if r["check"]["status"] == "unverified"]
    summary += [
        f"wrong answers caused by search: {sum(r['fault'] == 'search' for r in wrong)} | by model: {sum(r['fault'] == 'model' for r in wrong)}",
        f"flagged for review: {len(flagged)}/{len(rows)} (wrong among flagged: {sum(not r['ok'] for r in flagged)})",
        f"wrong answers the checker did NOT flag: {sum(r['check']['status'] == 'grounded' for r in wrong)}",
    ]
    out = ["# Real test results", ""] + summary + [""]
    for r in rows:
        out += [f"## {'OK' if r['ok'] else 'WRONG (' + r['fault'] + ')'} | {r['kind']} | {r['question']}",
                r["answer"].strip() or "(empty answer)",
                f"check: {r['check']['status']} {r['check']['problems']}",
                "sources: " + ", ".join(r["sources"]), ""]
    (ROOT / "results.md").write_text("\n".join(out), encoding="utf-8")
    print("\n" + "\n".join(summary) + f"\n\nfull answers: {ROOT / 'results.md'}")
    return rows


if __name__ == "__main__":
    main(*sys.argv[1:])
