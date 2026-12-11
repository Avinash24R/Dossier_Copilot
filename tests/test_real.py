"""Real documents, then a real model.

  python -m unittest tests.test_real -v     # model test is skipped without GW_URL and GW_KEY
"""
import os, re, unittest
from pypdf import PdfReader
from copilot import real_test as rt
from copilot.verify import normalize


class Documents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rt.download()
        cls.text = {k: normalize(" ".join(p.extract_text() or "" for p in PdfReader(rt.PDFS / k / "510k_summary.pdf").pages))
                    for k in rt.DOCS}

    def test_1_files_are_readable_and_correct(self):
        for k, text in self.text.items():
            with self.subTest(k):
                self.assertIn(k, text.upper(), "wrong file, or a scan with no text layer")

    def test_2_expected_answers_exist_in_the_documents(self):
        for item in rt.QA:
            for device, pattern in item["facts"]:
                with self.subTest(question=item["question"], pattern=pattern):
                    self.assertTrue(re.search(pattern, self.text[device]), "not found in the PDF text")


@unittest.skipUnless(os.getenv("GW_URL") and os.getenv("GW_KEY"), "GW_URL and GW_KEY not set")
class RealModel(unittest.TestCase):
    def test_model_answers(self):
        rows = rt.main()
        answerable = [r for r in rows if r["facts"]]
        with self.subTest("accuracy"):
            self.assertGreaterEqual(sum(r["ok"] for r in answerable) / len(answerable),
                                    float(os.getenv("MIN_CORRECT", "0.8")))
        with self.subTest("declines what the documents do not say"):
            self.assertEqual([r["question"] for r in rows if not r["facts"] and not r["ok"]], [])
