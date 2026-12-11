#!/usr/bin/env bash
# Set up, download the four FDA PDFs, run offline tests, search evaluation, then the real model.
cd "$(dirname "$0")" || exit 1
: "${GW_URL:?run: export GW_URL=https://your-gateway}"
: "${GW_KEY:?run: export GW_KEY=your-gateway-key}"
export GW_URL GW_KEY
[ -d .venv ] || python3 -m venv .venv || exit 1
. .venv/bin/activate
pip install -q -r requirements.txt || exit 1
python demo/make_corpus.py || exit 1
python -m unittest tests.test_all || exit 1
python -m copilot.real_test --retrieval-only || exit 1
python -m unittest tests.test_real -v
