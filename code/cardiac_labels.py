"""
Single source of truth for the cardiac label convention.

ACDC and M&Ms number LV and RV the OPPOSITE way round:

    label   ACDC                     M&Ms
      1     right ventricle cavity   left ventricle cavity
      2     myocardium               myocardium
      3     left ventricle cavity    right ventricle cavity

Training Step 0 on ACDC and evaluating on M&Ms without remapping silently compares
LV predictions against RV ground truth. Verified anatomically, not taken from the
dataset docs -- see `verify_convention` and analysis/figures/cardiac_label_conventions.png
(myocardium adjacency: ACDC 1/3 = 20.3%/87.9%, M&Ms 1/3 = 62.3%/11.0%, n=12 each).

CANONICAL is ACDC's numbering. Step 0 is trained on ACDC, so the model's native
output already speaks it -- only M&Ms needs remapping, once, at conversion time. Every
converter must map THROUGH this module rather than hardcoding "swap 1 and 3", and must
call `verify_convention` on what it wrote: a silent convention flip is exactly the class
of bug that only an automatic check catches (cf. the dummy (1,1,1) spacing in the
ReXGroundingCT masks).
"""
import numpy as np
from scipy import ndimage as ndi

CANONICAL = {
    1: "Right ventricle cavity",
    2: "Myocardium",
    3: "Left ventricle cavity",
}

# nnU-Net dataset.json labels block
NNUNET_LABELS = {"background": 0, "RV": 1, "MYO": 2, "LV": 3}

# Text queries for MedSAM3 Step 1. All three are in _TRAIN_QUERY_VOCAB verbatim,
# so no concept-mapping layer is needed here (unlike ReXGroundingCT).
QUERY_TEXT = {
    1: "Right ventricle cavity",
    2: "Myocardium",
    3: "Left Ventricle",
}

# source label -> CANONICAL label
SOURCE_TO_CANONICAL = {
    "ACDC": {1: 1, 2: 2, 3: 3},   # already canonical
    "MnMs": {1: 3, 2: 2, 3: 1},   # LV/RV swapped
}

# A convention flip INVERTS the ordering (e.g. LV 7% / RV 62%), so the discriminative
# signal is the gap, not either absolute value. An absolute RV cap is fragile: on apical
# slices the RV can touch little but septum (patient009_frame13: LV 100% / RV 37% --
# correct, but over a 35% cap).
LV_ADJACENCY_MIN = 0.35   # LV cavity is enclosed by myocardium
LV_RV_MARGIN = 0.15       # and must lead the RV by a clear margin


def remap(gt: np.ndarray, source: str) -> np.ndarray:
    """Map a source dataset's labels onto CANONICAL."""
    if source not in SOURCE_TO_CANONICAL:
        raise KeyError(f"unknown source {source!r}; add it to SOURCE_TO_CANONICAL")
    gt = np.rint(gt).astype(np.uint8)
    out = np.zeros_like(gt)
    for src, dst in SOURCE_TO_CANONICAL[source].items():
        out[gt == src] = dst
    return out


def myo_adjacency(gt: np.ndarray, label: int) -> float:
    """Fraction of a label's 1-voxel dilation shell that is myocardium."""
    m = gt == label
    if not m.any():
        return float("nan")
    shell = ndi.binary_dilation(m) & ~m
    return float((shell & (gt == 2)).sum() / max(shell.sum(), 1))


def verify_convention(gt: np.ndarray) -> tuple[bool, str]:
    """Check a CANONICAL-labelled volume really has 3=LV (enclosed) and 1=RV.

    Returns (ok, message). Callers should treat ok=False as fatal -- a flipped
    convention produces plausible-looking files and a meaningless evaluation.
    """
    lv, rv = myo_adjacency(gt, 3), myo_adjacency(gt, 1)
    if np.isnan(lv) or np.isnan(rv):
        return True, f"check skipped, label missing (LV={lv:.2f} RV={rv:.2f})"
    ok = lv >= LV_ADJACENCY_MIN and (lv - rv) >= LV_RV_MARGIN
    return ok, f"myocardium adjacency LV(3)={lv*100:.0f}% RV(1)={rv*100:.0f}% (gap {(lv-rv)*100:.0f}pp)"
