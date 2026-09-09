"""Robust sentence segmentation for PDF-extracted econ prose (issues #1/#2).

Naive [.!?]-regex splitting fabricates boundaries at citation abbreviations
(et al., U.S., No., initials) and misses footnote-marker boundaries (".3 The
next..."). Validated against 172 hand-adjudicated disagreement boundaries on
80 census/mirror texts (scripts/validate_sentence_seg.py): pysbd + the merge
rule below tracks gold within ~0.1 sentences/text on every arm, where the
naive splitters err by +0.4 (AI windows) to +2.3 (extracted front matter).

words_per_sentence() additionally gates out non-prose debris segments
(front-matter blocks, math/figure fragments) before computing the ratio.
"""

import re

import pysbd

_SEG = pysbd.Segmenter(language="en", clean=False)
_DEHYPH = re.compile(r"(?<=[a-z])- (?=[a-z])")
_WORD = re.compile(r"[A-Za-z']+")
_DEBRIS = re.compile(r"@|©|https?://|Working Paper No\.|All rights reserved|"
                     r"JEL No\.|ABSTRACT")


def sentences(text):
    """pysbd segments, with fabricated continuation segments merged back.

    pysbd's known failure modes on this corpus (validated): splitting before
    inline enumerations '(a) .../(ii) .../1) ...' and before math operators
    ('= 0.', '< 0.'). Both produce segments that begin lowercase, with a
    bracket/digit, or with an operator - merge those into the predecessor.
    """
    text = _DEHYPH.sub("", " ".join(text.split()))
    out = []
    for s in _SEG.segment(text):
        s = s.strip()
        if not s:
            continue
        if out and (s[0].islower() or s[0] in "([{<=+-*/"
                    or re.match(r"\d{1,2}[).]\s", s)):
            out[-1] += " " + s
        else:
            out.append(s)
    return out


def _prose(seg):
    toks = seg.split()
    if not (4 <= len(toks) <= 80):
        return False
    if _DEBRIS.search(seg):
        return False
    alpha = sum(1 for t in toks if _WORD.fullmatch(t.strip("().,;:\"'")))
    return alpha / len(toks) >= 0.55


def words_per_sentence(text, min_sents=2):
    """Mean words/sentence over prose-gated segments, or None if too little
    prose survives the gate (also returns the kept-segment share)."""
    segs = sentences(text)
    kept = [s for s in segs if _prose(s)]
    if len(kept) < min_sents:
        return None, 0.0
    nw = sum(len(_WORD.findall(s)) for s in kept)
    return nw / len(kept), len(kept) / max(1, len(segs))
