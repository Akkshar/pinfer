#!/bin/sh
# Write the seed corpus for gguf_parse: the synthetic GGUF from the harness.
# Run from the repository root with a Python that has gguf and numpy, e.g.
#   PYTHON=~/pi-infer-work/harness-venv/bin/python fuzz/seed.sh
set -eu
mkdir -p fuzz/corpus/gguf_parse
"${PYTHON:-python3}" harness/synth.py fuzz/corpus/gguf_parse/synthetic.gguf
