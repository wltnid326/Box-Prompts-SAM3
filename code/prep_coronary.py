"""
Second diffuse thin-structure 2D task: coronary angiography.

  nnU-Net training : DCA1 (Cervantes-Sanchez et al., Appl. Sci. 2019), all 134 X-ray
                     angiograms with expert vessel masks, 300x300 grayscale
                     -> nnUNet_data/raw/Dataset005_DCA1 (same layout as Dataset001_FIVES)
  external test    : XCAD test set (Ma et al., ICCV 2021), 126 annotated 512x512 angiograms
                     -> nnUNet_data/external_eval/XCAD/{input,gt}  (pred/ is filled later by
                     nnUNetv2_predict), the layout eval_hybrid_v1.iter_dataset reads

Neither dataset is in the Medical-SAM3 training list (ARCADE, also coronary angiography, is,
so the concept is seen but these images are not). Raw downloads stay untouched under
raw_datasets/{DCA1,XCAD}.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from project_paths import EXTERNAL_EVAL, NNUNET_RAW, RAW_DATASETS

DCA1 = RAW_DATASETS / "DCA1" / "Database_134_Angiograms"
XCAD = RAW_DATASETS / "XCAD" / "XCAD" / "test"


def prep_dca1():
    out = NNUNET_RAW / "Dataset005_DCA1"
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    ids = sorted(int(p.stem) for p in DCA1.glob("*.pgm") if not p.stem.endswith("_gt"))
    fg = []
    for i in ids:
        img = np.array(Image.open(DCA1 / f"{i}.pgm").convert("L"))
        gt = (np.array(Image.open(DCA1 / f"{i}_gt.pgm")) > 127).astype(np.uint8)
        assert img.shape == gt.shape, i
        Image.fromarray(img).save(out / "imagesTr" / f"dca1_{i:03d}_0000.png")
        Image.fromarray(gt).save(out / "labelsTr" / f"dca1_{i:03d}.png")
        fg.append(gt.mean())
    json.dump({"channel_names": {"0": "rgb_to_0_1"}, "labels": {"background": 0, "vessel": 1},
               "numTraining": len(ids), "file_ending": ".png", "name": "DCA1",
               "reference": "Cervantes-Sanchez et al., Applied Sciences 9(24):5507 (2019)",
               "description": "DCA1 coronary angiograms, all 134 used for training; external test is XCAD."},
              open(out / "dataset.json", "w"), indent=4)
    print(f"DCA1: {len(ids)} cases, vessel fraction {np.mean(fg):.3f}")


def prep_xcad():
    out = EXTERNAL_EVAL / "XCAD"
    (out / "input").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    cases = sorted(p.stem for p in (XCAD / "images").glob("*.png"))
    fg = []
    for c in cases:
        img = np.array(Image.open(XCAD / "images" / f"{c}.png").convert("L"))
        gt = np.array(Image.open(XCAD / "masks" / f"{c}.png").convert("L")) > 127
        assert img.shape == gt.shape, c
        Image.fromarray(img).save(out / "input" / f"{c}_0000.png")
        Image.fromarray((gt * 255).astype(np.uint8)).save(out / "gt" / f"{c}.png")
        fg.append(gt.mean())
    print(f"XCAD test: {len(cases)} cases, vessel fraction {np.mean(fg):.3f}")


if __name__ == "__main__":
    prep_dca1()
    prep_xcad()
