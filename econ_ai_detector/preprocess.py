"""Text normalisation, windowing and the prose gate, exactly as at training time."""

import re
import unicodedata

from .sentseg import words_per_sentence

WINDOW = 250      # words per scoring window
MIN_TAIL = 120    # drop a trailing window shorter than this
TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-", "−": "-", "ﬁ": "fi", "ﬂ": "fl"})
_DEBRIS = re.compile(r"@|©|https?://|Working Paper No\.|All rights reserved|"
                     r"JEL No\.|ABSTRACT")
_REFS = re.compile(r"\n\s*(references|bibliography)\s*\n", re.I)


def normalize(text: str) -> str:
    """NFKC, straight quotes, digits -> 0 (numbers carry vintage, not style)."""
    text = unicodedata.normalize("NFKC", text).translate(TRANS)
    text = re.sub(r"\d+(?:[.,]\d+)*", "0", text)
    return re.sub(r"\s+", " ", text).strip()


def windows(text: str) -> list[str]:
    """Consecutive 250-word windows of the normalised text."""
    w = normalize(text).split()
    out = [" ".join(w[i:i + WINDOW]) for i in range(0, len(w), WINDOW)]
    if len(out) > 1 and len(out[-1].split()) < MIN_TAIL:
        out.pop()
    return out


def prose_ok(window: str) -> bool:
    """Prose gate: drops front matter, tables, math and reference fragments.
    Applied to the human calibration registers when the thresholds were set;
    apply it to anything that is not already clean body prose."""
    if _DEBRIS.search(window):
        return False
    _, kept = words_per_sentence(window)
    return kept >= 0.5


def cut_references(text: str) -> str:
    """Drop everything from a References/Bibliography heading onward."""
    cuts = [m.start() for m in _REFS.finditer(text) if m.start() > 0.4 * len(text)]
    return text[: cuts[-1]] if cuts else text


def pdf_text(path: str) -> str:
    import fitz  # pymupdf
    doc = fitz.open(path)
    return "\n".join(page.get_text() for page in doc)
