"""Numbers for the Quarto pages. Every figure shown comes from here.

Loads data/headline_numbers.json (written by make_numbers.py) and refuses to
run if any number FAILed, so a page can never quote an unverified figure.
"""
import json
from pathlib import Path

_N = json.loads((Path(__file__).resolve().parent / "data" / "headline_numbers.json").read_text())
assert _N["all_pass"], "headline_numbers.json has a FAIL: run make_numbers.py and fix it first"

V = {k: r["value"] for k, r in _N["numbers"].items()}       # values
SRC = {k: r["source"] for k, r in _N["numbers"].items()}    # file:line
STATUS = {k: r["status"] for k, r in _N["numbers"].items()}
S = _N["statements"]                                        # agreed sentences


def f3(x):  # AUC-style
    return f"{x:.3f}"


def f1(x):
    return f"{x:.1f}"


def n(x):   # integer with thousands separator
    return f"{int(x):,}"


def src(key):
    return SRC[key].replace("analysis/audit/runlogs/", "") if SRC[key] else "derived"


# Date range of the public daily table, computed (not typed)
import csv as _csv
with open(Path(__file__).resolve().parent / "data" / "haze_daily.csv") as _f:
    _dates = [r["date"] for r in _csv.DictReader(_f)]
from datetime import date as _date
D_START = _date.fromisoformat(_dates[0]).strftime("%B %Y")
D_END = _date.fromisoformat(_dates[-1]).strftime("%B %Y")
