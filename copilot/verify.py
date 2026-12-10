"""Deterministic checks on a model answer. Anything that fails goes to a human
as 'unverified'; it is never shown as a fact. Passing these checks does NOT
prove the answer is right - a reviewer still signs off."""
import re

ABSTAIN = "NOT FOUND IN SOURCES"
CITE = re.compile(r"\[S\d+(?:\s*,\s*S\d+)*\]")   # [S1] or [S1, S2]
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def verify(answer, sources):
    if ABSTAIN in answer:
        return {"status": "abstained", "problems": []}
    problems = []
    cited = {int(n) for group in CITE.findall(answer) for n in re.findall(r"\d+", group)}
    if not cited:
        problems.append("no citation")
    bad = sorted(n for n in cited if not 1 <= n <= len(sources))
    if bad:
        problems.append(f"cites sources that do not exist: {bad}")
    support = " ".join(sources[n - 1]["text"] for n in cited if 1 <= n <= len(sources))
    known = set(NUMBER.findall(support))
    missing = sorted(set(NUMBER.findall(CITE.sub("", answer))) - known)
    if missing:
        problems.append(f"numbers not in cited sources: {missing}")
    return {"status": "unverified" if problems else "grounded", "problems": problems}
