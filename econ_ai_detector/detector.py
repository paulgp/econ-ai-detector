"""Load the v3 ensemble and score texts.

Two window scorers, one paper rule:
  LR   word(1-2gram) + char_wb(3-5gram) TF-IDF logistic regression -> P(AI)
  NN   DistilRoBERTa-base fine-tuned classifier -> logit margin (AI - human)
  rule paper flagged if 2nd-highest LR prob >= t_lr AND 2nd-highest NN margin >= t_nn
The k=2 rule exploits the fact that human false positives are isolated windows
while genuinely AI papers flag several.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse

from .preprocess import cut_references, pdf_text, prose_ok, windows

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
HF_MODEL = "paulgp85/econ-ai-detector-distilroberta-v3"   # override with nn_path=


@dataclass
class Result:
    n_windows: int
    n_scored: int
    lr_probs: list
    nn_margins: list
    lr_k2: float
    nn_k2: float
    flagged: bool
    target_fpr: str
    thresholds: dict

    def to_dict(self):
        return {"flagged": self.flagged, "target_fpr": self.target_fpr,
                "lr_k2": self.lr_k2, "nn_margin_k2": self.nn_k2,
                "thresholds": self.thresholds, "n_windows": self.n_windows,
                "n_scored": self.n_scored,
                "windows": [{"lr_prob": float(a), "nn_margin": float(b)}
                            for a, b in zip(self.lr_probs, self.nn_margins)]}


class Detector:
    def __init__(self, nn_path: str | None = None, device: str | None = None,
                 target_fpr: str = "0.001"):
        m = joblib.load(MODELS / "lr_v3.joblib")
        self.word_v, self.char_v, self.clf = m["word_v"], m["char_v"], m["clf"]
        thr = json.load(open(MODELS / "thresholds.json"))
        self.target_fpr = target_fpr
        self.thr = thr["operating_points"][target_fpr]
        self._nn_path = nn_path or HF_MODEL
        self._device = device
        self._nn = None

    # ---- scorers
    def lr_scores(self, texts):
        if not texts:
            return np.array([])
        X = sparse.hstack([self.word_v.transform(texts), self.char_v.transform(texts)])
        return self.clf.predict_proba(X)[:, 1]

    def _load_nn(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev = self._device or ("mps" if torch.backends.mps.is_available()
                               else "cuda" if torch.cuda.is_available() else "cpu")
        self._tok = AutoTokenizer.from_pretrained(self._nn_path)
        self._nn = AutoModelForSequenceClassification.from_pretrained(self._nn_path).to(dev).eval()
        self._dev = dev

    def nn_margins(self, texts, batch=16):
        import torch
        if self._nn is None:
            self._load_nn()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self._tok(texts[i:i + batch], truncation=True, max_length=384,
                                padding=True, return_tensors="pt").to(self._dev)
                logits = self._nn(**enc).logits.float()
                out.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    # ---- paper rule
    @staticmethod
    def _k2(v):
        s = sorted(v, reverse=True)
        return float(s[1]) if len(s) > 1 else -1e9

    def score_windows(self, wins):
        lr = self.lr_scores(wins)
        nn = self.nn_margins(wins)
        lr_k2, nn_k2 = self._k2(lr), self._k2(nn)
        return lr, nn, lr_k2, nn_k2, (lr_k2 >= self.thr["lr_k2_min"] and
                                       nn_k2 >= self.thr["nn_margin_k2_min"])

    def score(self, text: str, gate: bool = True) -> Result:
        wins = windows(text)
        kept = [w for w in wins if prose_ok(w)] if gate else wins
        lr, nn, lr_k2, nn_k2, flag = self.score_windows(kept)
        return Result(len(wins), len(kept), lr.tolist(), nn.tolist(), lr_k2, nn_k2, flag,
                      self.target_fpr, {"lr_k2_min": self.thr["lr_k2_min"],
                                        "nn_margin_k2_min": self.thr["nn_margin_k2_min"]})

    def score_pdf(self, path: str, gate: bool = True) -> Result:
        return self.score(cut_references(pdf_text(path)), gate=gate)


def score_text(text: str, **kw) -> Result:
    return Detector(**kw).score(text)
