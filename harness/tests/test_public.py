"""What must never be in the repository, because it may be public."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[2]
# Written in parts, so that this file does not match itself.
BANNED = {
    "hardware (MAC) address": r"\b([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b",
    "private key": "BEGIN [A-Z ]*PRIVATE" + " KEY",
    "access token": "(hf|ghp|gho|ghs)" + "_[A-Za-z0-9]{20,}",
    "e-mail address": r"[A-Za-z0-9._%+-]+@(gmail|outlook|hotmail|yahoo|proton)" + r"\.",
}


def test_no_private_details_in_tracked_files():
    # -P: git's other regex engine needs 20 s for the same search.
    cmd = ["git", "grep", "-nIPo", "|".join(f"({p})" for p in BANNED.values())]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode in (0, 1), r.stderr
    # Only the places: the finding itself does not belong in a public CI log.
    places = [":".join(line.split(":", 2)[:2]) for line in r.stdout.splitlines()]
    assert not places, f"one of {list(BANNED)} in {len(places)} places: {places[:5]}"


def test_the_pattern_finds_an_address():
    assert re.search(BANNED["hardware (MAC) address"], "macaddr=" + ":".join(["0a"] * 6))
    assert not re.search(BANNED["hardware (MAC) address"], "macaddr=xx:xx:xx:xx:xx:xx")
