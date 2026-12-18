"""
MedSAM3 baseline on M&Ms — the cardiac track's `MedSAM3_only` arm.

M&Ms is the only cardiac set verified absent from MedSAM3's 139 training sources, so it
is the one that can carry a clean baseline. ACDC cannot: `MRI_MR_Heart_ACDC` is in that
list, which is fine for training Step 0 but disqualifies it as an evaluation set.

Reuses the ReXGroundingCT harness (`build_model` / `run_one`) so the protocol, the 504
resolution fix and the OOM handling are shared rather than reimplemented. Two
things differ:

  * Intensity. CT has Hounsfield units and a fixed lung window; MRI has arbitrary units,
    so we clip to per-VOLUME percentiles. Volume-wide, not per-slice -- the repo's
    slice_to_rgb min-maxes each slice on its own range, the cross-slice inconsistency.
  * Three structures per case instead of one target. Each is queried separately with its
    own text (cardiac_labels.QUERY_TEXT); all three phrases are in _TRAIN_QUERY_VOCAB
    verbatim, so no concept-mapping layer is needed.

Usage:
    python eval_medsam3_zeroshot_cardiac.py --limit 10          # smoke
    python eval_medsam3_zeroshot_cardiac.py --run-tag B0_MnMs
"""
from project_paths import NNUNET_RAW, EXTERNAL_EVAL
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from cardiac_labels import CANONICAL, QUERY_TEXT
from eval_medsam3_zeroshot_rex import CKPT_3D, OUT_DIR, build_model, run_one

EXT = EXTERNAL_EVAL / "MnMs"
# ACDC = Step 0's training set, already in CANONICAL labels (convert_cardiac_to_nnunet.py).
# Used ONLY to calibrate the threshold for MedSAM3-v1 -- never an evaluation set.
ACDC = NNUNET_RAW / "Dataset004_ACDC"
SOURCES = {"mnms": (EXT / "input", EXT / "gt"), "acdc": (ACDC / "imagesTr", ACDC / "labelsTr")}


def load_case(case: str, pct, source: str = "mnms"):
    """(imgs[Z,X,Y] percentile-clipped, gt[Z,X,Y]) — slice-first, like the CT loader."""
    img_dir, gt_dir = SOURCES[source]
    img = np.asanyarray(nib.load(img_dir / f"{case}_0000.nii.gz").dataobj).astype(np.float32)
    gt = np.rint(np.asanyarray(nib.load(gt_dir / f"{case}.nii.gz").dataobj)).astype(np.uint8)
    lo, hi = np.percentile(img, pct)
    img = np.clip(img, lo, hi)
    return np.transpose(img, (2, 0, 1)), np.transpose(gt, (2, 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT_3D))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--img-size", type=int, default=504)
    ap.add_argument("--num-stages", type=int, default=8)
    ap.add_argument("--stage-stride", type=int, default=1)
    ap.add_argument("--protocol", choices=["window", "volume"], default="window")
    ap.add_argument("--box-source", choices=["none", "oracle", "nnunet"], default="none")
    ap.add_argument("--nnunet-pred-dir", default=str(EXT / "pred"),
                    help="Step 0 predictions over the same cases (box-source=nnunet)")
    ap.add_argument("--pct", type=float, nargs=2, default=[1.0, 99.0])
    ap.add_argument("--run-tag", default="B0_MnMs")
    ap.add_argument("--source", choices=list(SOURCES), default="mnms",
                    help="acdc = calibration only (Step 0 training set)")
    ap.add_argument("--calibrate-thresholds", type=float, nargs="+", default=None,
                    help="sweep these thresholds on --limit cases (model built once) and exit")
    args = ap.parse_args()

    cases = sorted(p.name[:-7] for p in SOURCES[args.source][1].glob("*.nii.gz"))
    if args.limit:
        cases = cases[: args.limit]
    print(f"[{args.run_tag}] {args.source} {len(cases)} cases x 3 structures | box={args.box_source}", flush=True)

    model = build_model(args.ckpt, args.threshold, img_size=args.img_size)
    if args.calibrate_thresholds:
        data = [load_case(c, args.pct, args.source) for c in cases]
        for t in args.calibrate_thresholds:
            model.score_threshold_detection = model.new_det_thresh = t
            ds, oom = {lab: [] for lab in CANONICAL}, 0
            for imgs, gt in data:
                for lab in CANONICAL:
                    r = run_one(model, imgs, gt == lab, QUERY_TEXT[lab], args.num_stages,
                                args.stage_stride, args.protocol, "none", None)
                    if r == "OOM":
                        oom += 1
                    elif r:
                        ds[lab].append(r[0])
            allv = [d for v in ds.values() for d in v]
            print(f"  thresh={t:<5} Dice={np.mean(allv)*100:6.2f}% " + " ".join(
                f"{CANONICAL[l][:5]}={np.mean(v)*100:5.1f}" for l, v in ds.items()) + f" OOM={oom}", flush=True)
        return
    rows, n_oom = [], 0
    for i, case in enumerate(cases, 1):
        imgs, gt = load_case(case, args.pct, args.source)
        pred = None
        if args.box_source == "nnunet":
            pp = Path(args.nnunet_pred_dir) / f"{case}.nii.gz"
            if pp.exists():
                pred = np.transpose(
                    np.rint(np.asanyarray(nib.load(pp).dataobj)).astype(np.uint8), (2, 0, 1))
        for lab, name in CANONICAL.items():
            # Step 0 is multi-class here, so the box comes from the SAME structure the
            # text asks for -- no component-picking heuristic is needed (unlike the
            # class-agnostic lesion Step 0).
            p3 = (pred == lab) if pred is not None else None
            r = run_one(model, imgs, gt == lab, QUERY_TEXT[lab],
                        args.num_stages, args.stage_stride, args.protocol,
                        args.box_source, p3)
            if r == "OOM":
                n_oom += 1
                continue
            if r is None:
                continue
            d, u, nfr = r
            rows.append({"case": case, "label": lab, "structure": name,
                         "query_text": QUERY_TEXT[lab], "dice": d, "iou": u})
        if i % 10 == 0 or i == len(cases):
            m = np.mean([x["dice"] for x in rows]) * 100 if rows else 0
            print(f"  [{i}/{len(cases)}] running Dice={m:.2f}% (n={len(rows)}, OOM={n_oom})",
                  flush=True)

    by = {}
    for lab, name in CANONICAL.items():
        v = [x["dice"] for x in rows if x["label"] == lab]
        by[name] = (float(np.mean(v)) * 100, len(v)) if v else (0.0, 0)
    overall = float(np.mean([x["dice"] for x in rows])) * 100 if rows else 0.0

    print(f"\n=== {args.run_tag} ===")
    for name, (d, n) in by.items():
        print(f"  {name:<24} Dice={d:6.2f}%  (n={n})")
    print(f"  {'mean over all':<24} Dice={overall:6.2f}%  (n={len(rows)}, OOM={n_oom})")

    out = OUT_DIR / f"cardiac_zeroshot_{args.run_tag}.json"
    with open(out, "w") as f:
        json.dump({"summary": {"run_tag": args.run_tag, "n_cases": len(cases),
                               "dice_pct": overall, "by_structure": by,
                               "n_oom": n_oom, "config": vars(args)},
                   "per_case": rows}, f, indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
