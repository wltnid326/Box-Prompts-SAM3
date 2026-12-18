"""
Text-only probe on XCAD before committing to the coronary task.
The harm hypothesis needs a model whose TEXT prompt already finds the target, so we first
check text-only Dice of both models for a few prompt wordings. Same video path, checkpoints
and thresholds as the main 2D table (eval_box_ablation_2d.MODELS / run); no boxes.

Usage: python probe_text_coronary.py --model medicalsam3 [--limit 40]
"""
import argparse
import json
import time

import numpy as np
from PIL import Image

import hybrid_inference
from eval_box_ablation_2d import MODELS, run
from eval_hybrid_v1 import dice_iou
from project_paths import ANALYSIS, EXTERNAL_EVAL

TEXTS = ["Vessel", "Blood vessel", "Coronary artery", "Artery"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--texts", nargs="+", default=TEXTS)
    ap.add_argument("--limit", type=int, default=40)
    args = ap.parse_args()
    cfg = MODELS[args.model]
    model = hybrid_inference.load_finetuned_video_model(cfg["ckpt"], thresh=cfg["thresh"])
    root = EXTERNAL_EVAL / "XCAD"
    cases = sorted(p.stem for p in (root / "gt").glob("*.png"))[:args.limit]
    rows, t0 = [], time.time()
    for text in args.texts:
        for c in cases:
            gt = np.array(Image.open(root / "gt" / f"{c}.png")) > 127
            img = np.array(Image.open(root / "input" / f"{c}_0000.png").convert("RGB"))
            m1, m2, maxp, ndet = run(model, img, text, [])
            rows.append({"text": text, "case": c, "step1_dice": dice_iou(m1, gt)[0], "step2_dice": dice_iou(m2, gt)[0],
                         "max_prob": maxp, "n_det": ndet, "area_ratio": float(m1.sum() / max(gt.sum(), 1))})
        sel = [r for r in rows if r["text"] == text]
        print(f"{args.model} '{text}': Step1 {np.mean([r['step1_dice'] for r in sel]) * 100:.2f} "
              f"Step2 {np.mean([r['step2_dice'] for r in sel]) * 100:.2f} "
              f"zero-det {np.mean([r['n_det'] == 0 for r in sel]):.0%} n={len(sel)} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(rows, open(ANALYSIS / f"probe_text_xcad_{args.model}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
