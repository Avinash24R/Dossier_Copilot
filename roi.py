"""Profit impact ESTIMATE. Every input is an assumption: replace with real figures.

profit increase % = (savings - running cost) / current profit
All values below are fractions of revenue unless noted.
"""
MARGIN, STAFF, RUN = 0.20, 0.60, 0.01      # profit margin, staff cost, AI running cost
DOC_SHARE = 0.40                           # share of staff time spent on document work

SCENARIOS = {"conservative": 0.10, "base": 0.25, "optimistic": 0.35}   # time saved on that work


def uplift(saved, margin=MARGIN, staff=STAFF, doc=DOC_SHARE, run=RUN):
    return (staff * doc * saved - run) / margin


if __name__ == "__main__":
    for name, saved in SCENARIOS.items():
        print(f"{name:13s} time saved {saved:.0%} -> estimated profit increase {uplift(saved):+.0%}")
    print(f"break-even time saved: {RUN / (STAFF * DOC_SHARE):.1%}")
