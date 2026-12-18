"""
Relative parameter change of fine-tuned checkpoints vs their starting point, per parameter
group.

An earlier run found the Medical-SAM3 ReX collapse concentrated in detector.dot_prod_scoring (20.57%
median relative change = rotation of the text-candidate scoring head). This repeats the
measurement for the MedSAM3-v1 FIVES run, epoch by epoch.

Usage:
    python param_drift_v1.py --start <merged.pt> --ckpts <ep1.pt> <ep5.pt> ...
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

GROUPS = [
    "detector.dot_prod_scoring", "detector.transformer.decoder", "detector.segmentation_head",
    "detector.transformer.encoder", "detector.geometry_encoder", "detector.backbone.vision_backbone",
    "detector.backbone.language_backbone", "tracker.sam_mask_decoder", "tracker.maskmem_backbone",
    "tracker.transformer", "tracker",
]


def load(p):
    sd = torch.load(p, map_location="cpu", weights_only=False)
    return sd["model"] if isinstance(sd, dict) and "model" in sd else sd


def group_of(k):
    for g in GROUPS:
        if k.startswith(g):
            return g
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    a = ap.parse_args()
    s0 = load(a.start)
    for p in a.ckpts:
        s1 = load(p)
        rel = defaultdict(list)
        for k, v in s1.items():
            if k not in s0 or not torch.is_floating_point(v) or v.numel() < 2:
                continue
            w0 = s0[k].float()
            n0 = w0.norm().item()
            if n0 == 0:
                continue
            rel[group_of(k)].append((v.float() - w0).norm().item() / n0)
        print(f"== {p.split('/')[-3]}/{p.split('/')[-1]}")
        for g in GROUPS + ["other"]:
            if rel[g]:
                print(f"  {g:38s} median rel change {np.median(rel[g])*100:7.2f}%  max {np.max(rel[g])*100:7.2f}%  (n={len(rel[g])})")


if __name__ == "__main__":
    main()
