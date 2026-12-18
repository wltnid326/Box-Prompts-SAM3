"""
Generate stratified 5-fold splits_final.json for Dataset001_FIVES and Dataset002_DRIVE,
replacing nnU-Net's default random 5-fold splitter.

- FIVES: stratify by disease label encoded in the case id suffix (_A/_D/_G/_N -> AMD/DR/Glaucoma/Normal).
- DRIVE: only 20 cases, no disease label -> stratify by vessel pixel ratio tercile (computed fresh,
  cheap at this size) so folds aren't skewed by chance given the tiny N.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedKFold

from nnunetv2.paths import nnUNet_raw, nnUNet_preprocessed

N_SPLITS = 5
SEED = 12345


def fold_dicts(case_ids, strata, n_splits=N_SPLITS, seed=SEED):
    case_ids = np.array(case_ids)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for train_idx, val_idx in skf.split(case_ids, strata):
        splits.append({
            "train": sorted(case_ids[train_idx].tolist()),
            "val": sorted(case_ids[val_idx].tolist()),
        })
    return splits


def fives_splits():
    img_dir = Path(nnUNet_raw) / "Dataset001_FIVES" / "imagesTr"
    case_ids, labels = [], []
    for f in sorted(img_dir.glob("*_0000.png")):
        case_id = f.name[:-len("_0000.png")]  # fives_100_A
        disease = case_id.rsplit("_", 1)[-1]  # A / D / G / N
        case_ids.append(case_id)
        labels.append(disease)
    print("FIVES disease label counts:", {l: labels.count(l) for l in sorted(set(labels))})
    return fold_dicts(case_ids, labels)


def drive_splits():
    img_dir = Path(nnUNet_raw) / "Dataset002_DRIVE" / "imagesTr"
    lbl_dir = Path(nnUNet_raw) / "Dataset002_DRIVE" / "labelsTr"
    case_ids, ratios = [], []
    for f in sorted(img_dir.glob("*_0000.png")):
        case_id = f.name[:-len("_0000.png")]  # drive_21
        mask = np.array(Image.open(lbl_dir / f"{case_id}.png"))
        ratios.append(float((mask > 0).mean()))
        case_ids.append(case_id)
    ratios = np.array(ratios)
    # tercile bins for stratification (n=20 -> ~6-7 per bin, enough for 5-fold)
    bins = np.quantile(ratios, [1 / 3, 2 / 3])
    strata = np.digitize(ratios, bins)
    print("DRIVE vessel-ratio tercile counts:", {int(b): int((strata == b).sum()) for b in sorted(set(strata))})
    return fold_dicts(case_ids, strata)


def write_splits(dataset_name, splits):
    out_dir = Path(nnUNet_preprocessed) / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "splits_final.json"
    with open(out_path, "w") as f:
        json.dump(splits, f, indent=2)
    for i, s in enumerate(splits):
        print(f"  fold {i}: train={len(s['train'])} val={len(s['val'])}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    print("=== FIVES ===")
    write_splits("Dataset001_FIVES", fives_splits())
    print("=== DRIVE ===")
    write_splits("Dataset002_DRIVE", drive_splits())
