"""
Convert FIVES (train split) and DRIVE (training split) into nnU-Net v2 raw format.

Design decisions (agreed 2026-08-17):
- FIVES and DRIVE are separate nnU-Net datasets (different training stages: pretrain vs fine-tune).
- STARE / CHASE_DB1 are held out entirely -> not converted here.
- MedSAM3 internally force-resizes every input to 1008x1008 (non-aspect-preserving stretch,
  see sam3/model/sam3_image_processor.py), so we do NOT need to match resolutions across datasets
  for the pipeline to run. We DO pad non-square images to square so that internal resize doesn't
  distort aspect ratio. FIVES is already square (2048x2048); DRIVE (565x584) gets zero-padded.
- Residual scale differences across datasets are handled via scale augmentation,
  not by forcing a common resolution here.
"""
from project_paths import RAW_DATASETS
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw

RAW = RAW_DATASETS


def pad_to_square(arr, pad_value):
    h, w = arr.shape[:2]
    if h == w:
        return arr
    size = max(h, w)
    pad_h = size - h
    pad_w = size - w
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    if arr.ndim == 3:
        pad_width = ((top, bottom), (left, right), (0, 0))
    else:
        pad_width = ((top, bottom), (left, right))
    return np.pad(arr, pad_width, mode="constant", constant_values=pad_value)


def save_image(arr_rgb, out_path):
    Image.fromarray(arr_rgb.astype(np.uint8), mode="RGB").save(out_path)


def save_label(mask_bool, out_path):
    Image.fromarray(mask_bool.astype(np.uint8), mode="L").save(out_path)


def convert_fives(dataset_id=1):
    name = f"Dataset{dataset_id:03d}_FIVES"
    out = Path(nnUNet_raw) / name
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    (out / "imagesTs").mkdir(parents=True, exist_ok=True)
    (out / "labelsTs").mkdir(parents=True, exist_ok=True)

    base = RAW / "FIVES" / "FIVES_extracted"
    n_tr = 0
    for split, img_dst, lbl_dst in [("train", "imagesTr", "labelsTr"), ("test", "imagesTs", "labelsTs")]:
        img_dir = base / split / "Original"
        gt_dir = base / split / "Ground truth"
        for img_path in sorted(img_dir.glob("*.png")):
            case = f"fives_{img_path.stem}"
            gt_path = gt_dir / img_path.name
            img_arr = np.array(Image.open(img_path).convert("RGB"))
            mask_arr = np.array(Image.open(gt_path).convert("L")) > 127
            save_image(img_arr, out / img_dst / f"{case}_0000.png")
            save_label(mask_arr, out / lbl_dst / f"{case}.png")
            if split == "train":
                n_tr += 1

    generate_dataset_json(
        output_folder=str(out),
        channel_names={0: "rgb_to_0_1", 1: "rgb_to_0_1", 2: "rgb_to_0_1"},
        labels={"background": 0, "vessel": 1},
        num_training_cases=n_tr,
        file_ending=".png",
        dataset_name="FIVES",
        reference="Jin, Huang, Zhou et al., Sci Data 9, 475 (2022)",
        description="FIVES fundus vessel segmentation, train split (nnU-Net Tr) + official test split kept as Ts (not used in CV).",
        converted_by="nnUNet_medSAM3 pipeline",
    )
    print(f"{name}: {n_tr} training cases")
    return out


def convert_drive(dataset_id=2):
    name = f"Dataset{dataset_id:03d}_DRIVE"
    out = Path(nnUNet_raw) / name
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)

    base = RAW / "DRIVE" / "DRIVE" / "training"
    n_tr = 0
    for img_path in sorted((base / "images").glob("*_training.tif")):
        idx = img_path.name.split("_")[0]
        lbl_path = base / "1st_manual" / f"{idx}_manual1.gif"
        case = f"drive_{idx}"

        img_arr = np.array(Image.open(img_path).convert("RGB"))
        mask_arr = np.array(Image.open(lbl_path).convert("L")) > 127

        img_arr = pad_to_square(img_arr, pad_value=0)
        mask_arr = pad_to_square(mask_arr.astype(np.uint8), pad_value=0).astype(bool)

        save_image(img_arr, out / "imagesTr" / f"{case}_0000.png")
        save_label(mask_arr, out / "labelsTr" / f"{case}.png")
        n_tr += 1

    generate_dataset_json(
        output_folder=str(out),
        channel_names={0: "rgb_to_0_1", 1: "rgb_to_0_1", 2: "rgb_to_0_1"},
        labels={"background": 0, "vessel": 1},
        num_training_cases=n_tr,
        file_ending=".png",
        dataset_name="DRIVE",
        reference="Staal et al., IEEE TMI 2004",
        description="DRIVE official training split (20 cases, has 1st_manual GT). Zero-padded to square "
                     "(584x584) before saving to avoid aspect-ratio distortion downstream. "
                     "Official test split excluded (no public GT).",
        converted_by="nnUNet_medSAM3 pipeline",
    )
    print(f"{name}: {n_tr} training cases")
    return out


if __name__ == "__main__":
    convert_fives()
    convert_drive()
