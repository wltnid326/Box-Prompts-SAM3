"""
Convert STARE and CHASE_DB1 raw images (and GT masks) into nnU-Net inference-ready
PNG format ({case}_0000.png), matching Dataset001_FIVES's file_ending/channel setup.
GT masks are saved separately (not passed to nnU-Net) for later Dice computation.
"""
from project_paths import RAW_DATASETS, EXTERNAL_EVAL
from pathlib import Path
import numpy as np
from PIL import Image

RAW = RAW_DATASETS
OUT = EXTERNAL_EVAL


def prep_stare():
    img_dir = OUT / "STARE" / "input"
    gt_dir = OUT / "STARE" / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for img_path in sorted((RAW / "STARE" / "images").glob("*.ppm")):
        case = img_path.stem  # im0001
        gt_path = RAW / "STARE" / "labels-ah" / f"{case}.ah.ppm"
        img = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(gt_path).convert("L")) > 127
        Image.fromarray(img).save(img_dir / f"{case}_0000.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(gt_dir / f"{case}.png")
        n += 1
    print(f"STARE: {n} cases prepped")


def prep_chase():
    img_dir = OUT / "CHASE_DB1" / "input"
    gt_dir = OUT / "CHASE_DB1" / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for img_path in sorted((RAW / "CHASE_DB1").glob("*.jpg")):
        case = img_path.stem  # Image_01L
        gt_path = RAW / "CHASE_DB1" / f"{case}_1stHO.png"
        img = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(gt_path).convert("L")) > 127
        Image.fromarray(img).save(img_dir / f"{case}_0000.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(gt_dir / f"{case}.png")
        n += 1
    print(f"CHASE_DB1: {n} cases prepped")


if __name__ == "__main__":
    prep_stare()
    prep_chase()
