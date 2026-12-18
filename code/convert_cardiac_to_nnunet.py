"""
ACDC -> nnU-Net Dataset004 (Step 0 training) and M&Ms -> external_eval (held out).

Both datasets are cine cardiac MRI; only the ED and ES timepoints carry ground truth.
ACDC stores them as separate `_frameNN.nii.gz` files, M&Ms as two timepoints inside one
4D `_sa.nii.gz`, so each needs its own reader -- but both go through
`cardiac_labels.remap` and both are checked by `cardiac_labels.verify_convention`
before anything is written (M&Ms numbers LV/RV the opposite way round).

Roles: ACDC trains Step 0, M&Ms is external evaluation only. M&Ms is
also the only cardiac set verified absent from MedSAM3's 139 training sources, so it is
the one that can carry a clean MedSAM3 baseline; ACDC is in that list
(`MRI_MR_Heart_ACDC`), which is fine for training but not for evaluation.

Source data are only read, never modified.

Usage:
    python convert_cardiac_to_nnunet.py --limit 5     # smoke
    python convert_cardiac_to_nnunet.py
"""
from project_paths import RAW_DATASETS, NNUNET_RAW, EXTERNAL_EVAL
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from cardiac_labels import NNUNET_LABELS, remap, verify_convention

RAW = RAW_DATASETS
ACDC = RAW / "ACDC/ACDC/database"
MNMS = RAW / "MnMs/OpenDataset"
DS = NNUNET_RAW / "Dataset004_ACDC"
EXT = EXTERNAL_EVAL / "MnMs"


def orthonormalize(affine):
    """Snap the direction cosines to the nearest orthonormal set (polar decomposition).

    Two M&Ms subjects (C8O0P2, E3F5U2) ship direction cosines that are off orthonormal
    by ~1e-4. nibabel tolerates it; ITK does not ("ITK only supports orthonormal
    direction cosines"), so SimpleITK -- and therefore nnU-Net's reader -- refuses the
    file and takes the whole prediction run down with it. The error is in the source
    data, not in the conversion, and at 1e-4 it is numerical noise, so we correct it
    rather than drop two subjects.
    """
    A = np.array(affine, dtype=float)
    R = A[:3, :3]
    zooms = np.linalg.norm(R, axis=0)
    if (zooms == 0).any():
        return A
    U, _, Vt = np.linalg.svd(R / zooms)
    A[:3, :3] = (U @ Vt) * zooms
    return A


def save(arr, ref, path):
    hdr = ref.header.copy()
    hdr.set_data_dtype(arr.dtype)
    aff = orthonormalize(ref.affine)
    img = nib.Nifti1Image(arr, aff, hdr)
    img.set_sform(aff, code=1)
    img.set_qform(aff, code=1)
    nib.save(img, path)


def convert_acdc(limit, report):
    for d in (DS / "imagesTr", DS / "labelsTr"):
        d.mkdir(parents=True, exist_ok=True)
    pats = sorted(p for p in (ACDC / "training").glob("patient*") if p.is_dir())
    if limit:
        pats = pats[:limit]
    n = 0
    for p in pats:
        for gt_path in sorted(p.glob("*_frame*_gt.nii.gz")):
            img_path = Path(str(gt_path).replace("_gt.nii.gz", ".nii.gz"))
            if not img_path.exists():
                continue
            img = nib.load(img_path)
            gt = remap(np.asanyarray(nib.load(gt_path).dataobj), "ACDC")
            ok, msg = verify_convention(gt)
            report.append(("ACDC", gt_path.stem, ok, msg))
            if not ok:
                raise SystemExit(f"label convention check failed: {gt_path}\n  {msg}")
            case = gt_path.name.replace("_gt.nii.gz", "")
            save(np.asanyarray(img.dataobj).astype(np.float32), img,
                 DS / "imagesTr" / f"{case}_0000.nii.gz")
            save(gt, img, DS / "labelsTr" / f"{case}.nii.gz")
            n += 1
    with open(DS / "dataset.json", "w") as f:
        json.dump({"channel_names": {"0": "MRI"}, "labels": NNUNET_LABELS,
                   "numTraining": n, "file_ending": ".nii.gz",
                   "description": "ACDC cine cardiac MRI, ED+ES frames. Canonical "
                                  "labels via analysis/cardiac_labels.py."}, f, indent=2)
    print(f"ACDC: {n} cases -> {DS}")
    return n


def mnms_ed_es(meta):
    idx = {}
    for r in meta:
        code = r.get("External code") or r.get("")
        try:
            idx[code] = (int(float(r["ED"])), int(float(r["ES"])))
        except (KeyError, ValueError, TypeError):
            pass
    return idx


def convert_mnms(splits, limit, report):
    for d in (EXT / "input", EXT / "gt"):
        d.mkdir(parents=True, exist_ok=True)
    meta_csv = next(MNMS.parent.rglob("*Dataset_information*.csv"), None)
    ed_es = mnms_ed_es(list(csv.DictReader(open(meta_csv)))) if meta_csv else {}

    cases = []
    for sp in splits:
        cases += sorted((MNMS / sp).glob("*/*_sa_gt.nii.gz"))
    if limit:
        cases = cases[:limit]

    n, mism = 0, 0
    for gt_path in cases:
        code = gt_path.name.split("_")[0]
        img_path = Path(str(gt_path).replace("_gt.nii.gz", ".nii.gz"))
        if not img_path.exists():
            continue
        g4 = np.rint(np.asanyarray(nib.load(gt_path).dataobj)).astype(np.uint8)
        im4 = nib.load(img_path)
        a4 = np.asanyarray(im4.dataobj)
        ts = [t for t in range(g4.shape[3]) if g4[..., t].max() > 0]
        if ed_es.get(code) and sorted(ts) != sorted(ed_es[code]):
            mism += 1   # annotated timepoints disagree with the metadata CSV
        for tag, t in zip(("ED", "ES"), ts):
            gt = remap(g4[..., t], "MnMs")
            ok, msg = verify_convention(gt)
            report.append(("MnMs", f"{code}_{tag}", ok, msg))
            if not ok:
                raise SystemExit(f"label convention check failed: {gt_path} t={t}\n  {msg}")
            ref3 = nib.Nifti1Image(a4[..., t], im4.affine, im4.header)
            save(a4[..., t].astype(np.float32), ref3, EXT / "input" / f"{code}_{tag}_0000.nii.gz")
            save(gt, ref3, EXT / "gt" / f"{code}_{tag}.nii.gz")
            n += 1
    print(f"M&Ms: {n} cases -> {EXT}"
          + (f"  ({mism} disagree with ED/ES in the metadata CSV -- GT used)" if mism else ""))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mnms-splits", nargs="*", default=["Testing"],
                    help="Testing(136) / Validation(34) / Training/Labeled(150)")
    args = ap.parse_args()

    report = []
    convert_acdc(args.limit, report)
    convert_mnms(args.mnms_splits, args.limit, report)

    bad = [r for r in report if not r[2]]
    print(f"\nlabel convention check: {len(report)} volumes, {len(report)-len(bad)} passed / {len(bad)} failed")
    for src in ("ACDC", "MnMs"):
        vals = [r[3] for r in report if r[0] == src][:2]
        for v in vals:
            print(f"  {src}: {v}")


if __name__ == "__main__":
    main()
