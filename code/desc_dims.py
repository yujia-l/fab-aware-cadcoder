"""Longest overall dimension stated in a Text2CAD description (digits or spelled-out numbers)."""
import re

W = "zero one two three four five six seven eight nine".split()
SPELL = re.compile(r"\b(?:(?:%s)\s+)+point(?:\s+(?:%s))+\b" % ("|".join(W), "|".join(W)))


def _spelled(m):
    a, b = m.group(0).split("point")
    return "".join(str(W.index(t)) for t in a.split()) + "." + "".join(str(W.index(t)) for t in b.split())


NUM = r"(\d+(?:\.\d+)?)"
PATS = [rf"{NUM}\s*(?:units?|meters?|millimeters?|mm)?\s*(?:in\s+)?(?:length|width|height|depth|diameter)",
        rf"(?:length|width|height|depth|diameter)(?:\s+and\s+width)?\s+(?:of\s+)?(?:approximately\s+|about\s+)?{NUM}"]


def longest_stated(text):
    text = text.split("description:")[-1].split("Fabrication requirement")[0]
    text = SPELL.sub(_spelled, text)
    vals = [float(x) for p in PATS for x in re.findall(p, text, re.I)]
    vals = [v for v in vals if 0 < v < 100]
    return max(vals) if vals else None
