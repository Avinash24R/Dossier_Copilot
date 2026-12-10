"""Flags values that disagree between documents of the same device (for example
the shelf life on the label vs. in the risk file) before a submission goes out.

Usage: python -m copilot.consistency data/chunks.jsonl
"""
import collections, re, sys
from .retrieve import Index

FIELDS = {
    "shelf_life_months": r"shelf[- ]life(?: of| is|:)?\s*(\d+)\s*months",
    "sterilization": r"steril(?:ized|ised|ization|isation)(?: method)?(?: by| using| is|:)?\s*(ethylene oxide|gamma irradiation|steam)",
    "max_storage_c": r"stor(?:e|age)[^.]{0,40}?(?:below|up to|maximum of)\s*(\d+)\s*(?:°\s*)?C\b",
    "risk_class": r"(?:risk )?class(?:ification)?(?: is|:)?\s*(IIa|IIb|III|I)\b",
}


def check(index):
    found = collections.defaultdict(lambda: collections.defaultdict(set))
    for c in index.chunks:
        for field, pattern in FIELDS.items():
            for m in re.finditer(pattern, c["text"], re.I):
                found[(c["device"], field)][m.group(1).lower()].add(f"{c['doc']} p.{c['page']}")
    return [{"device": d, "field": f, "values": {v: sorted(s) for v, s in vals.items()}}
            for (d, f), vals in sorted(found.items()) if len(vals) > 1]


if __name__ == "__main__":
    for issue in check(Index(sys.argv[1])):
        print(f"{issue['device']}: {issue['field']} disagrees -> {issue['values']}")
