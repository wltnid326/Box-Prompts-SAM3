"""
2D vessel hybrid (Step 0 nnU-Net -> Step 1 Detector -> Step 2 Tracker) with MedSAM3-v1.

The pipeline is NOT reimplemented: it calls hybrid_inference.run_hybrid on the
SAM3 video model built by hybrid_inference.load_finetuned_video_model, exactly as
eval_full_hybrid_external.py did for Medical-SAM3. What changes is only the checkpoint
(default: the LoRA-merged MedSAM3-v1, or a fine-tuned epoch) and the detection threshold,
which is a model attribute -- so one model build serves every threshold in --thresholds.

Datasets:
  CHASE_DB1 / STARE : external evaluation (n=28 / 20), mask_0 = nnU-Net's own prediction
  DRIVE             : CALIBRATION ONLY (20 labelled images, never an eval set). There is no
                      nnU-Net prediction on DRIVE, so mask_0 = GT -- boxes come from GT grid
                      tiles; this picks a threshold, it is not a result.
Random box strategy: one random.Random(42) shared across datasets in CHASE_DB1 -> STARE
order, same as eval_full_hybrid_external.py.

Usage:
    python eval_hybrid_v1.py --datasets DRIVE --thresholds 0.05 0.1 0.2 0.3 0.4 0.5 --run-tag cal_DRIVE
    python eval_hybrid_v1.py --thresholds 0.3 --box-strategies best random center none --run-tag zs
    python eval_hybrid_v1.py --ckpt <epoch.pt> --thresholds 0.3 --run-tag fives_ep1
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from PIL import Image

import hybrid_inference  # inserts Medical-SAM3 at sys.path[0] -> its `sam3` (needed: same code as training)
import sam3
from project_paths import ANALYSIS, EXTERNAL_EVAL, MEDICAL_SAM3_REPO, MEDSAM3V1_MERGED, NNUNET_RAW

assert str(MEDICAL_SAM3_REPO) in sam3.__file__, f"expected Medical-SAM3's sam3, got {sam3.__file__}"


def dice_iou(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    s = pred.sum() + gt.sum()
    return float(2 * inter / s if s else 1.0), float(inter / union if union else 1.0)


def iter_dataset(name, limit=None, mask0_source="nnunet"):
    """Yield (case, image_rgb, mask0_bool, gt_bool). mask0_source="gt" = oracle Step 0
    (grid-tile boxes from the GT instead of nnU-Net's prediction; the 2D oracle-box arm on
    the same video path as the nnU-Net-box arm)."""
    if name == "DRIVE":
        root = NNUNET_RAW / "Dataset002_DRIVE"
        cases = sorted(p.stem for p in (root / "labelsTr").glob("*.png"))
        for c in cases[:limit] if limit else cases:
            gt = np.array(Image.open(root / "labelsTr" / f"{c}.png")) > 0
            yield c, np.array(Image.open(root / "imagesTr" / f"{c}_0000.png").convert("RGB")), gt, gt
        return
    root = EXTERNAL_EVAL / name
    cases = sorted(p.stem for p in (root / "gt").glob("*.png"))
    for c in cases[:limit] if limit else cases:
        gt = np.array(Image.open(root / "gt" / f"{c}.png")) > 127
        m0 = gt if mask0_source == "gt" else np.array(Image.open(root / "pred" / f"{c}.png")) > 0
        yield (c, np.array(Image.open(root / "input" / f"{c}_0000.png").convert("RGB")), m0, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(MEDSAM3V1_MERGED))
    ap.add_argument("--datasets", nargs="+", default=["CHASE_DB1", "STARE"])
    ap.add_argument("--thresholds", type=float, nargs="+", required=True)
    ap.add_argument("--box-strategies", nargs="+", default=["best"],
                    choices=["best", "random", "center", "none"])
    ap.add_argument("--text", default="Vessel")
    ap.add_argument("--mask0-source", choices=["nnunet", "gt"], default="nnunet",
                    help="gt = oracle boxes from GT grid tiles")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--out-prefix", default="medsam3v1_hybrid",
                    help="result file prefix; e.g. medicalsam3_hybrid for Medical-SAM3")
    args = ap.parse_args()

    out = ANALYSIS / f"{args.out_prefix}_{args.run_tag}.json"
    part = out.with_suffix(".partial.json")
    rows = json.load(open(part)) if part.exists() else []
    done = {(r["thresh"], r["box_strategy"], r["dataset"], r["case"]) for r in rows}

    model = hybrid_inference.load_finetuned_video_model(args.ckpt, thresh=args.thresholds[0])
    t0 = time.time()
    for thresh in args.thresholds:
        model.score_threshold_detection = thresh
        model.new_det_thresh = thresh
        for strat in args.box_strategies:
            rng = random.Random(42)  # same seed/order as eval_full_hybrid_external.py
            for ds in args.datasets:
                for case, img, mask0, gt in iter_dataset(ds, args.limit, args.mask0_source):
                    key = (thresh, strat, ds, case)
                    # "random" re-runs finished cases on resume so the shared rng is consumed
                    # in the same order and later picks stay identical.
                    if key in done and strat != "random":
                        continue
                    try:
                        o = hybrid_inference.run_hybrid(model, img, mask0, text_prompt=args.text,
                                                        box_strategy=strat, rng=rng)
                    except torch.OutOfMemoryError:
                        # Candidate explosion (collapsed fine-tunes emit ~1000 detections).
                        # Counted as a failed prediction (Dice 0) and flagged, not dropped.
                        torch.cuda.empty_cache()
                        if key not in done:
                            rows.append({"thresh": thresh, "box_strategy": strat, "dataset": ds, "case": case,
                                         "step1_dice": 0.0, "step1_iou": 0.0, "step2_dice": 0.0, "step2_iou": 0.0,
                                         "oom": True, "area_gt": int(gt.sum())})
                        continue
                    if key in done:
                        continue
                    m2 = o["mask_2"] if o["mask_2"] is not None else np.zeros_like(gt)
                    d1, i1 = dice_iou(o["mask_1"], gt)
                    d2, i2 = dice_iou(m2, gt)
                    rows.append({"thresh": thresh, "box_strategy": strat, "dataset": ds, "case": case,
                                 "step1_dice": d1, "step1_iou": i1, "step2_dice": d2, "step2_iou": i2,
                                 "n_tile_boxes": o["n_tile_boxes_found"],
                                 "box_used": o["n_boxes_used_as_prompt"],
                                 "area1": int(o["mask_1"].sum()), "area2": int(m2.sum()),
                                 "area_gt": int(gt.sum())})
                json.dump(rows, open(part, "w"))
                sel = [r for r in rows if (r["thresh"], r["box_strategy"], r["dataset"]) == (thresh, strat, ds)]
                print(f"thresh={thresh} box={strat:6s} {ds:9s} n={len(sel):2d} "
                      f"Step1={np.mean([r['step1_dice'] for r in sel])*100:6.2f} "
                      f"Step2={np.mean([r['step2_dice'] for r in sel])*100:6.2f}  "
                      f"({time.time()-t0:.0f}s)", flush=True)

    summary = {}
    for r in rows:
        k = f"{r['thresh']}|{r['box_strategy']}|{r['dataset']}"
        summary.setdefault(k, []).append(r)
    summary = {k: {"n": len(v),
                   "step1_dice": float(np.mean([r["step1_dice"] for r in v])) * 100,
                   "step1_iou": float(np.mean([r["step1_iou"] for r in v])) * 100,
                   "step2_dice": float(np.mean([r["step2_dice"] for r in v])) * 100,
                   "step2_iou": float(np.mean([r["step2_iou"] for r in v])) * 100,
                   "n_oom": int(sum(r.get("oom", False) for r in v))}
               for k, v in summary.items()}
    json.dump({"summary": summary, "config": vars(args), "per_case": rows}, open(out, "w"), indent=2)
    part.unlink(missing_ok=True)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
