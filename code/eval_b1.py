from project_paths import EXTERNAL_EVAL
from pathlib import Path
import numpy as np
from PIL import Image

BASE = EXTERNAL_EVAL


def dice_iou(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    dice = (2 * inter) / (pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) > 0 else 1.0
    iou = inter / union if union > 0 else 1.0
    return dice, iou


def eval_dataset(name):
    pred_dir = BASE / name / "pred"
    gt_dir = BASE / name / "gt"
    dices, ious = [], []
    for gt_path in sorted(gt_dir.glob("*.png")):
        case = gt_path.stem
        pred_path = pred_dir / f"{case}.png"
        if not pred_path.exists():
            print(f"missing pred for {case}")
            continue
        gt = np.array(Image.open(gt_path)) > 127
        pred = np.array(Image.open(pred_path)) > 0
        d, i = dice_iou(pred, gt)
        dices.append(d)
        ious.append(i)
    print(f"{name}: n={len(dices)} Dice={np.mean(dices)*100:.2f}% IoU={np.mean(ious)*100:.2f}%")
    return np.mean(dices), np.mean(ious)


if __name__ == "__main__":
    eval_dataset("STARE")
    eval_dataset("CHASE_DB1")
