"""BM25 retrieval, plus device scoping: if the question names a device, only
that device's documents are searched. Dossiers of sibling products are nearly
identical, so unscoped search easily cites the wrong product."""
import collections, hashlib, json, math, pathlib, re

TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOP = set("a an the of for to is are what which how does do in on and or be with its it this".split())


def tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


class Index:
    def __init__(self, path):
        raw = pathlib.Path(path).read_bytes()
        self.version = hashlib.sha256(raw).hexdigest()[:16]   # changes when documents change
        self.chunks = [json.loads(l) for l in raw.decode().splitlines()]
        self.tf = [collections.Counter(tokens(c["text"] + " " + c["doc"].replace("_", " ")))
                   for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        self.df = collections.Counter(t for tf in self.tf for t in tf)
        self.devices = {c["device"] for c in self.chunks}

    def devices_in(self, question):
        """Every indexed device named in the question (DX-10 never matches DX-101)."""
        q = question.lower()
        return sorted(d for d in self.devices if re.search(
            r"(?<![a-z0-9])" + r"[-\s]?".join(re.findall(r"[a-z]+|\d+", d.lower())) + r"(?![a-z0-9])", q))

    def search(self, question, k=4, scope=True):
        """Top k passages. A question naming several devices gets k for each."""
        named = self.devices_in(question) if scope else []
        if named:
            return [c for d in named for c in self._rank(question, k, d)]
        return self._rank(question, k, None)

    def _rank(self, question, k, device):
        n, scored = len(self.chunks), []
        for i, tf in enumerate(self.tf):
            if device and self.chunks[i]["device"] != device:
                continue
            s = 0.0
            for t in set(tokens(question)):
                if t in tf:
                    idf = math.log(1 + (n - self.df[t] + .5) / (self.df[t] + .5))
                    s += idf * tf[t] * 2.5 / (tf[t] + 1.5 * (.25 + .75 * self.len[i] / self.avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self.chunks[i] for _, i in scored[:k]]
