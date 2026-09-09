import argparse
import json
import sys

from .detector import Detector


def main():
    ap = argparse.ArgumentParser(
        prog="econ-ai-detect",
        description="Flag AI-generated text in an economics paper (v3 ensemble, "
                    "paper-level rule calibrated to a 0.1%% false-positive rate on "
                    "pre-2020 economics prose).")
    ap.add_argument("path", help="a .txt file of prose, or a .pdf")
    ap.add_argument("--no-gate", action="store_true",
                    help="score every window; by default non-prose windows "
                         "(front matter, tables, math) are dropped first")
    ap.add_argument("--nn", default=None,
                    help="local directory or Hugging Face id of the DistilRoBERTa half "
                         "(default: paulgp85/econ-ai-detector-distilroberta-v3)")
    ap.add_argument("--target-fpr", default="0.001", choices=["0.001", "0.005", "0.01"],
                    help="operating point (paper-level false-positive rate); default 0.001")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()

    det = Detector(nn_path=args.nn, target_fpr=args.target_fpr)
    if args.path.lower().endswith(".pdf"):
        res = det.score_pdf(args.path, gate=not args.no_gate)
    else:
        res = det.score(open(args.path, encoding="utf-8", errors="replace").read(),
                        gate=not args.no_gate)
    if args.json:
        json.dump(res.to_dict(), sys.stdout, indent=1)
        print()
        return
    verdict = "AI text detected" if res.flagged else "no AI text detected"
    print(f"{verdict}  (rule: 2nd-highest window LR prob {res.lr_k2:.3f} vs "
          f"{res.thresholds['lr_k2_min']:.3f}; NN margin {res.nn_k2:.2f} vs "
          f"{res.thresholds['nn_margin_k2_min']:.2f}; {res.n_scored} of {res.n_windows} "
          f"windows scored)")
    hot = sum(1 for a, b in zip(res.lr_probs, res.nn_margins)
              if a >= res.thresholds["lr_k2_min"] and b >= res.thresholds["nn_margin_k2_min"])
    print(f"windows above both thresholds: {hot}")


if __name__ == "__main__":
    main()
