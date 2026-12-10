"""Builds a FICTIONAL corpus (no real company, product or patient data), a QA
set, and a few deliberately planted contradictions."""
import json, pathlib, random
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

HERE = pathlib.Path(__file__).parent
S = getSampleStyleSheet()
KINDS = ["Demo Catheter", "Demo Cannula", "Demo Dressing", "Demo Glucose Strip"]
PLANTED = {("DX-103", "label"), ("DX-107", "risk_file"), ("DX-110", "label")}


def main(seed=7):
    rnd = random.Random(seed)
    qa = []
    for i in range(1, 13):
        dev, kind = f"DX-{100 + i}", KINDS[i % 4]
        life, temp = rnd.choice([24, 36, 60]), rnd.choice([25, 30])
        method = rnd.choice(["ethylene oxide", "gamma irradiation"])
        cls = rnd.choice(["IIa", "IIb"])
        wrong = {24: 36, 36: 60, 60: 24}[life]
        shelf = lambda doc: wrong if (dev, doc) in PLANTED else life
        pubs = rnd.randint(8, 40)
        docs = {
            "technical_file": f"{dev} is a fictional {kind}. Risk class: {cls}. Sterilized by {method}.",
            "label": f"{dev} {kind}. Shelf life: {shelf('label')} months. Store below {temp} C. Single use only.",
            "risk_file": f"Risk management for {dev}. Packaging ageing study supports a shelf life of {shelf('risk_file')} months. Main residual risk is local irritation.",
            "clinical_evaluation": f"Clinical evaluation report for {dev}. {pubs} publications were appraised. No new safety signal was identified.",
        }
        folder = HERE / "corpus" / dev
        folder.mkdir(parents=True, exist_ok=True)
        for name, body in docs.items():
            SimpleDocTemplate(str(folder / f"{name}.pdf"), invariant=1).build(
                [Paragraph(f"{name.replace('_', ' ').title()} - FICTIONAL DEMO DATA", S["Title"]),
                 Paragraph(body, S["BodyText"])])
        for question, doc, expected in [
            (f"What is the risk class of {dev}?", "technical_file", cls),
            (f"How is {dev} sterilized?", "technical_file", method),
            (f"At what temperature should {dev} be stored?", "label", str(temp)),
            (f"Which ageing study evidence exists for {dev}?", "risk_file", str(shelf("risk_file"))),
            (f"How many publications were appraised for {dev}?", "clinical_evaluation", str(pubs)),
        ]:
            qa.append({"question": question, "device": dev, "doc": doc, "expected": expected})
    (HERE / "qa.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qa))


if __name__ == "__main__":
    main()
