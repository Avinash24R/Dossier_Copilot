import json, tempfile, pathlib, unittest
from copilot.answer import build_request, headers
from copilot.consistency import check
from copilot.ingest import ingest
from copilot.llm_eval import score
from copilot.retrieve import Index
from copilot.verify import ABSTAIN, verify
from training.prepare_data import prepare

SRC = [{"text": "Shelf life: 36 months. Store below 25 C."}]


class Verify(unittest.TestCase):
    def test_grounded(self):
        self.assertEqual(verify("Shelf life is 36 months [S1].", SRC)["status"], "grounded")

    def test_wrong_number(self):
        self.assertEqual(verify("Shelf life is 60 months [S1].", SRC)["status"], "unverified")

    def test_missing_and_fake_citation(self):
        self.assertEqual(verify("Shelf life is 36 months.", SRC)["status"], "unverified")
        self.assertEqual(verify("36 months [S9].", SRC)["status"], "unverified")

    def test_grouped_citation(self):
        self.assertEqual(verify("Shelf life is 36 months [S1, S1].", SRC)["status"], "grounded")

    def test_model_punctuation(self):
        self.assertEqual(verify("Store below 25 C \u3010S1\u2020L2\u3011.", SRC)["status"], "grounded")

    def test_abstain(self):
        self.assertEqual(verify(ABSTAIN, SRC)["status"], "abstained")


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        out = pathlib.Path(cls.tmp.name) / "c.jsonl"
        ingest("demo/corpus", out)
        cls.path, cls.index = out, Index(out)

    def test_rerun_adds_nothing(self):
        self.assertEqual(ingest("demo/corpus", self.path)[0], 0)

    def test_device_scope(self):
        self.assertTrue(all(c["device"] == "DX-105" for c in self.index.search("How is DX-105 sterilized?")))

    def test_comparison_gets_both_devices(self):
        found = self.index.search("Compare the label of DX-101 and DX-102")
        self.assertEqual({c["device"] for c in found}, {"DX-101", "DX-102"})

    def test_planted_contradictions(self):
        self.assertEqual({i["device"] for i in check(self.index)}, {"DX-103", "DX-107", "DX-110"})

    def test_request_fits_gateway_contract(self):
        body = build_request("q", self.index.chunks[:4], "auto")
        self.assertEqual(set(body), {"model", "messages", "temperature", "max_tokens", "stream"})
        self.assertLessEqual(len(body["messages"][1]["content"]), 16000)
        self.assertEqual(headers("k", self.index.version)["x-cache-mode"], "exact_only")


class Data(unittest.TestCase):
    def test_split_never_leaks_and_drops_bad_rows(self):
        rows = [{"question": f"q{i}", "answer": "a", "context": "c", "doc_id": f"d{i % 40}"} for i in range(400)]
        rows += [rows[0], {"question": "x", "answer": "mail a@b.com", "context": "c", "doc_id": "d"}]
        out, dropped = prepare(rows)
        docs = {k: {m["messages"][1]["content"].split(")")[0] for m in v} for k, v in out.items()}
        self.assertFalse(docs["train"] & docs["test"] or docs["train"] & docs["val"])
        self.assertEqual(dropped, 2)


class Score(unittest.TestCase):
    def test_scoring(self):
        src = [{"device": "D", "doc": "label", "text": "Store below 25 C."}]
        item = {"device": "D", "doc": "label", "expected": "25"}
        got = score(item, "Below 25 C [S1].", src)
        self.assertTrue(got["correct"] and got["right_citation"])
        self.assertFalse(score(item, "Below 30 C [S1].", src)["correct"])
        self.assertTrue(score({"expected": None}, ABSTAIN, src)["abstained_correctly"])


if __name__ == "__main__":
    unittest.main()
