"""Make the harness scripts (synth.py, inspect_diff.py, ...) importable from the tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
