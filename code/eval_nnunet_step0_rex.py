"""
Step 0 (nnU-Net) evaluation on ReXGroundingCT val -- the "nnU-Net baseline" for the 3D
track.

nnU-Net cannot solve this task: it takes no text, so it cannot say WHICH finding a region
is. It only produces the class-agnostic "lesion region" mask it was trained on. So a
single number comparable to B0's per-finding Dice does not exist. We measure three
things instead, and they answer different questions:

  1) CLASS-AGNOSTIC QUALITY -- prediction vs the OR-merge of all findings, per volume.
     "Does nnU-Net find lesion tissue at all?" Not comparable to per-finding numbers.

  2) ORACLE-SELECTION CEILING -- for each finding, pick the predicted connected component
     that maximizes Dice against THAT finding's GT, using the GT to choose. This is what
     perfect text selection could get from Step 0 output alone, and it IS on the same
     axis as B0. Directly comparable, and it bounds the hybrid's localization.

  3) DETECTION RECALL -- fraction of findings covered by any predicted component. This is
     the HARD ceiling: if Step 0 misses a finding there is no box, and no amount of
     Step 1/2 refinement recovers it.

  ! (2) is a ceiling on using Step 0 masks AS-IS. The hybrid can still beat it on
    boundaries, since MedSAM3 refines. (3) is the one that cannot be beaten.

Because the task is text-conditioned selection over a class-agnostic proposal set,
Step 0 should be tuned for RECALL, not precision. Over-detection is what the text is there to
filter; a miss is unrecoverable.

Source data are only read, never modified.

Usage:
    # predictions first (nnUNetv2_predict -i .../imagesTs -o <pred_dir> -d 3 -c 3d_fullres -f 0)
    python eval_nnunet_step0_rex.py --pred-dir <pred_dir> --run-tag B1_3D_ep250
"""
from project_paths import REX_ROOT, NNUNET_RAW, ANALYSIS
import argparse
import json
from pathlib import Path

import cc3d
import nibabel as nib
import numpy as np

REX = REX_ROOT
RAW = NNUNET_RAW / "Dataset003_ReXGroundingCT"
OUT_DIR = ANALYSIS


def dice_iou(pred: np.ndarray, gt: np.ndarray):
    inter = int(np.logical_and(pred, gt).sum())
    ps, gs = int(pred.sum()), int(gt.sum())
    union = ps + gs - inter
    return (2 * inter / (ps + gs) if ps + gs else 1.0,
            inter / union if union else 1.0)


def load_findings(case: str) -> np.ndarray:
    """ReXGroundingCT seg is 4D: one channel per finding, instance ids inside."""
    arr = np.asanyarray(nib.load(REX / "segmentations" / f"{case}.nii.gz").dataobj)
    if arr.ndim == 3:
        arr = arr[None]
    return arr > 0


def eval_case(pred: np.ndarray, findings: np.ndarray, min_overlap: float):
    """Returns (class-agnostic dice/iou, per-finding oracle rows)."""
    union_gt = findings.any(axis=0)
    ca_dice, ca_iou = dice_iou(pred, union_gt)

    # Connected components of the prediction = the candidate set Step 1's text selects from.
    labels, n = cc3d.connected_components(pred.astype(np.uint8), connectivity=26,
                                          return_N=True)
    rows = []
    for fi in range(findings.shape[0]):
        gt = findings[fi]
        gt_sum = int(gt.sum())
        if gt_sum == 0:
            continue
        best_dice = best_iou = 0.0
        best_cov = 0.0
        # cc3d labels are 1..n; only components touching the GT can be the best match
        touching = np.unique(labels[gt])
        for cid in touching[touching > 0]:
            comp = labels == cid
            d, u = dice_iou(comp, gt)
            cov = int(np.logical_and(comp, gt).sum()) / gt_sum
            if d > best_dice:
                best_dice, best_iou = d, u
            best_cov = max(best_cov, cov)
        rows.append({
            "finding_idx": fi,
            "gt_voxels": gt_sum,
            "oracle_dice": best_dice,
            "oracle_iou": best_iou,
            "best_component_coverage": best_cov,
            "detected": bool(best_cov >= min_overlap),
        })
    return ca_dice, ca_iou, rows, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True,
                    help="nnUNetv2_predict output over imagesTs")
    ap.add_argument("--run-tag", default="B1_3D")
    ap.add_argument("--min-overlap", type=float, default=0.10,
                    help="fraction of a finding's GT a component must cover to count as detected")
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    cases = sorted(p.name[:-7] for p in pred_dir.glob("*.nii.gz"))
    if not cases:
        raise SystemExit(f"no prediction files: {pred_dir}")
    print(f"[{args.run_tag}] {len(cases)} cases")

    ca_d, ca_i, all_rows, ncomp = [], [], [], []
    for i, case in enumerate(cases, 1):
        pred = np.asanyarray(nib.load(pred_dir / f"{case}.nii.gz").dataobj) > 0
        findings = load_findings(case)
        if pred.shape != findings.shape[1:]:
            print(f"  ! {case}: pred {pred.shape} != gt {findings.shape[1:]} — skipped")
            continue
        d, u, rows, n = eval_case(pred, findings, args.min_overlap)
        ca_d.append(d)
        ca_i.append(u)
        ncomp.append(n)
        for r in rows:
            r["case"] = case
        all_rows += rows
        if i % 10 == 0 or i == len(cases):
            print(f"  [{i}/{len(cases)}] class-agnostic Dice={np.mean(ca_d)*100:.2f}% | "
                  f"oracle Dice={np.mean([r['oracle_dice'] for r in all_rows])*100:.2f}% "
                  f"(n={len(all_rows)})", flush=True)

    od = np.array([r["oracle_dice"] for r in all_rows])
    det = np.array([r["detected"] for r in all_rows])
    sizes = np.array([r["gt_voxels"] for r in all_rows])

    summary = {
        "run_tag": args.run_tag,
        "n_cases": len(ca_d), "n_findings": len(all_rows),
        "class_agnostic_dice_pct": float(np.mean(ca_d)) * 100,
        "class_agnostic_iou_pct": float(np.mean(ca_i)) * 100,
        "oracle_dice_pct": float(od.mean()) * 100,
        "oracle_iou_pct": float(np.mean([r["oracle_iou"] for r in all_rows])) * 100,
        "detection_recall_pct": float(det.mean()) * 100,
        "mean_components_per_case": float(np.mean(ncomp)),
        "min_overlap": args.min_overlap,
    }

    print(f"\n=== {args.run_tag} ===")
    print(f"1) class-agnostic Dice   {summary['class_agnostic_dice_pct']:6.2f}%  "
          f"IoU {summary['class_agnostic_iou_pct']:.2f}%   (n={len(ca_d)} volumes)")
    print(f"2) oracle-ceiling Dice  {summary['oracle_dice_pct']:6.2f}%  "
          f"IoU {summary['oracle_iou_pct']:.2f}%   (n={len(all_rows)} findings)")
    print(f"3) detection recall       {summary['detection_recall_pct']:6.2f}%  "
          f"(some component covers at least {args.min_overlap:.0%} of the GT)")
    print(f"   components per case: {summary['mean_components_per_case']:.1f}")

    # by lesion size: detection recall -- missing small lesions is the main risk of this task
    print("\nby lesion size: detection recall:")
    edges = [0, 1000, 10000, 100000, 10**9]
    names = ["<1k", "1k~10k", "10k~100k", ">100k"]
    for lo, hi, nm in zip(edges[:-1], edges[1:], names):
        m = (sizes >= lo) & (sizes < hi)
        if m.sum():
            print(f"  {nm:>9} voxels  n={m.sum():4d}  recall={det[m].mean()*100:5.1f}%  "
                  f"oracle Dice={od[m].mean()*100:5.2f}%")

    out = OUT_DIR / f"rex_step0_{args.run_tag}.json"
    with open(out, "w") as f:
        json.dump({"summary": summary, "per_finding": all_rows}, f, indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
