"""
Convert ReXGroundingCT (3D chest CT grounding) + its CT-RATE source volumes into
nnU-Net v2 format for the Step 0 lesion-region detector.

Label definition (confirmed 2026-08-28): CLASS-AGNOSTIC BINARY. ReXGroundingCT's
seg is 4D -- one channel per free-text finding, with instance ids inside each channel --
and 79.7% of finding texts are unique free-form, so nnU-Net (fixed label set, no text
input) cannot key on the finding identity. We OR all channels into a single "lesion"
class: nnU-Net supplies 3D geometry/location, the text prompt in MedSAM3 Step 1 supplies
semantic selection. Roles stay orthogonal.

CRITICAL: the ReXGroundingCT .nii.gz masks carry a DUMMY affine -- header zooms
are (1,1,1) while the matching CT is e.g. (0.721,0.721,1.0). Spacing must be taken from
the CT volume. This script writes every label with the CT's own affine+header, so the
whole point of the study (nnU-Net's spacing-aware 3D preprocessing) is not silently lost.

Split roles (mirrors the 2D track):
  official train (2992) -> imagesTr/labelsTr   (nnU-Net training + its own CV)
  official val   (50)   -> imagesTs/labelsTs   (held out, our evaluation)
  official test  (100)  -> excluded (masks not public)

Source data are only read, never modified.
CT images are symlinked (not copied) into nnUNet_raw by default so no source
bytes are duplicated; pass --copy-images to materialize real copies instead.

Usage:
    python convert_rex_to_nnunet.py --limit 60 --dataset-id 93   # smoke
    python convert_rex_to_nnunet.py                              # full (id 3)
"""
from project_paths import REX_ROOT, CTRATE_ROOT, NNUNET_RAW, ANALYSIS
import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

REX = REX_ROOT
CTRATE = CTRATE_ROOT


def ct_path(case: str) -> Path:
    """train_10000_a_1 -> <split>_fixed/train_10000/train_10000_a/train_10000_a_1.nii.gz"""
    split, num, series, _recon = case.split("_")
    root = "train_fixed" if split == "train" else "valid_fixed"
    return CTRATE / root / f"{split}_{num}" / f"{split}_{num}_{series}" / f"{case}.nii.gz"


def load_split_index() -> dict[str, list[dict]]:
    return json.load(open(REX / "dataset.json"))


def merge_findings(seg_img) -> np.ndarray:
    """4D (n_findings, X, Y, Z) with per-channel instance ids -> binary (X, Y, Z) uint8."""
    arr = np.asanyarray(seg_img.dataobj)
    if arr.ndim == 4:
        arr = arr.any(axis=0)
    elif arr.ndim != 3:
        raise ValueError(f"unexpected seg ndim {arr.ndim} shape {arr.shape}")
    return (arr > 0).astype(np.uint8)


def write_label(mask: np.ndarray, ct_img, out_path: Path) -> None:
    """Write the binary mask using the CT's geometry -- never the mask file's dummy affine."""
    header = ct_img.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(mask, ct_img.affine, header), out_path)


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src)


def convert_case(case: str, img_dir: Path, lab_dir: Path, copy_images: bool) -> dict:
    cp = ct_path(case)
    ct = nib.load(cp)
    seg = nib.load(REX / "segmentations" / f"{case}.nii.gz")

    spatial = seg.shape[1:] if seg.ndim == 4 else seg.shape
    if tuple(spatial) != tuple(ct.shape):
        raise ValueError(f"{case}: seg spatial {spatial} != CT {ct.shape}")

    mask = merge_findings(seg)
    write_label(mask, ct, lab_dir / f"{case}.nii.gz")
    link_or_copy(cp, img_dir / f"{case}_0000.nii.gz", copy_images)

    zooms = tuple(round(float(z), 4) for z in ct.header.get_zooms()[:3])
    return {
        "case": case,
        "shape": list(ct.shape),
        "spacing_xyz": list(zooms),
        "n_findings": int(seg.shape[0]) if seg.ndim == 4 else 1,
        "lesion_voxels": int(mask.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", type=int, default=3)
    ap.add_argument("--dataset-name", default="ReXGroundingCT")
    ap.add_argument("--limit", type=int, default=None,
                    help="convert at most N train cases (and N//5 test cases) -- smoke runs")
    ap.add_argument("--copy-images", action="store_true",
                    help="copy CT files instead of symlinking them")
    args = ap.parse_args()

    ds_dir = NNUNET_RAW / f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    dirs = {k: ds_dir / k for k in ("imagesTr", "labelsTr", "imagesTs", "labelsTs")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    index = load_split_index()
    have_mask = {p.name[:-7] for p in (REX / "segmentations").glob("*.nii.gz")}
    train = [x["name"][:-7] for x in index["train"] if x["name"][:-7] in have_mask]
    test = [x["name"][:-7] for x in index["val"] if x["name"][:-7] in have_mask]
    if args.limit:
        train, test = sorted(train)[: args.limit], sorted(test)[: max(1, args.limit // 5)]
    print(f"train {len(train)} -> imagesTr | val {len(test)} -> imagesTs "
          f"(official test 100 excluded: masks not public)")

    records, failed = {"train": [], "test": []}, []
    for split, cases, img_key, lab_key in (
        ("train", train, "imagesTr", "labelsTr"),
        ("test", test, "imagesTs", "labelsTs"),
    ):
        for i, case in enumerate(cases, 1):
            try:
                records[split].append(
                    convert_case(case, dirs[img_key], dirs[lab_key], args.copy_images))
            except Exception as e:  # keep going; report at the end
                failed.append((case, f"{type(e).__name__}: {e}"))
            if i % 100 == 0 or i == len(cases):
                print(f"  [{split}] {i}/{len(cases)}")

    with open(ds_dir / "dataset.json", "w") as f:
        json.dump({
            "channel_names": {"0": "CT"},
            "labels": {"background": 0, "lesion": 1},
            "numTraining": len(records["train"]),
            "file_ending": ".nii.gz",
            "description": "ReXGroundingCT lesion regions (all findings OR-merged), "
                           "CT from CT-RATE. Step 0 detector",
        }, f, indent=2)

    side = ANALYSIS / "rex_case_index.json"
    with open(side, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\ndataset.json -> {ds_dir / 'dataset.json'}")
    print(f"case index (spacing/shape/findings) -> {side}")
    if failed:
        print(f"\n{len(failed)} failed:")
        for c, e in failed[:10]:
            print(f"  {c}: {e}")


if __name__ == "__main__":
    main()
