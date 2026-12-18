"""
E2/E3 for the 2D vessel task: how box geometry and box count change the box effect.

Same pipeline, data, text ("Vessel"), thresholds and checkpoints as the main table:
video path, Step 1 = 2-frame pseudo-video prompt, Step 2 = Tracker propagation. Only the
box prompt changes. Conditions (comma-free spec strings):

  none                       text only (reproduces the main-table row)
  {src}-best                 densest 4x4 grid tile, src = nnunet | gt (reproduces main rows)
  gt-best-s{S}               oracle tile box scaled by S about its centre (E2: size)
  gt-best-t{T}               oracle tile box shifted by T x its own width/height, direction
                             fixed per image (crc32 of the case id) so the T levels form a
                             curve per image (E2: position error)
  {src}-top4 / {src}-all     the 4 densest / all qualifying tiles as ONE multi-box visual
                             prompt (E3: does a single box fail because it is one box?)
  {src}-whole                one box around the whole mask (E3: box that covers everything)

Multi-box: SAM3's video API accepts only one box as the initial visual prompt
(sam3_video_inference._get_visual_prompt raises for N != 1). The detector's geometry
encoder itself takes N boxes (geometry_encoders.Prompt, sequence-first), so we replace
that one method on the model instance with a version that packs all N boxes into the
visual prompt; with N == 1 it builds exactly the same Prompt as the original.

Usage:
  python eval_box_ablation_2d.py --model medicalsam3 --run-tag ablation
  python eval_box_ablation_2d.py --model medsam3v1  --run-tag ablation
"""
import argparse
import json
import time
import types
import zlib

import numpy as np
import torch

import hybrid_inference  # puts Medical-SAM3's sam3 first on sys.path
from bbox_extraction import extract_grid_bboxes
from eval_hybrid_v1 import dice_iou, iter_dataset
from hybrid_inference import _extract_mask, boxes_xyxy_to_xywh_norm, build_pseudo_video
from project_paths import ANALYSIS, MEDICAL_SAM3_MERGED, MEDSAM3V1_MERGED
from sam3.model.geometry_encoders import Prompt

import tempfile

MODELS = {  # main-table settings
    "medicalsam3": dict(ckpt=str(MEDICAL_SAM3_MERGED), thresh=0.1),
    "medsam3v1": dict(ckpt=str(MEDSAM3V1_MERGED), thresh=0.1),
}
DEFAULT_CONDS = (["none", "nnunet-best", "gt-best"]
                 + [f"gt-best-s{s}" for s in (0.5, 0.75, 1.5, 2.0, 3.0)]
                 + [f"gt-best-t{t}" for t in (0.25, 0.5, 1.0)]
                 + [f"{src}-{sel}" for src in ("nnunet", "gt") for sel in ("top4", "all", "whole")])


def _multi_box_visual_prompt(self, inference_state, frame_idx, boxes_cxcywh, box_labels):
    """_get_visual_prompt without the one-box limit (see module docstring)."""
    is_new = (inference_state["per_frame_visual_prompt"][frame_idx] is None
              and inference_state["previous_stages_out"][frame_idx] is None)
    if not is_new:
        return self.__class__._get_visual_prompt(self, inference_state, frame_idx, boxes_cxcywh, box_labels)
    n = boxes_cxcywh.size(0)
    p = Prompt(box_embeddings=boxes_cxcywh[:, None, :].to(self.device),  # (N, 1, 4)
               box_mask=None, box_labels=box_labels[:, None].to(self.device),  # (N, 1)
               point_embeddings=None, point_mask=None, point_labels=None)
    inference_state["per_frame_visual_prompt"][frame_idx] = p
    return boxes_cxcywh[n:], box_labels[n:], p


def tile_density(box, mask):
    x0, y0, x1, y1 = box
    return int(mask[y0:y1 + 1, x0:x1 + 1].sum())


def perturb(box, w, h, scale=1.0, shift=0.0, theta=0.0):
    """Inclusive pixel box -> continuous [X0, X1) extent -> scale/shift -> clip -> pixels.
    scale=1, shift=0 returns the input box unchanged. A box shifted off the image keeps
    its size by sliding back inside (clamp), so the box never degenerates."""
    X0, Y0, X1, Y1 = float(box[0]), float(box[1]), float(box[2]) + 1, float(box[3]) + 1
    bw, bh = X1 - X0, Y1 - Y0
    cx = (X0 + X1) / 2 + shift * bw * np.cos(theta)
    cy = (Y0 + Y1) / 2 + shift * bh * np.sin(theta)
    nw, nh = min(bw * scale, w), min(bh * scale, h)
    nx0 = min(max(0.0, cx - nw / 2), w - nw)
    ny0 = min(max(0.0, cy - nh / 2), h - nh)
    x0, y0 = int(round(nx0)), int(round(ny0))
    x1, y1 = max(x0, int(round(nx0 + nw)) - 1), max(y0, int(round(ny0 + nh)) - 1)
    return (x0, y0, min(x1, w - 1), min(y1, h - 1))


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    area = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    return inter / (area(a) + area(b) - inter)


def boxes_for(cond, case, nn_mask, gt_mask, w, h):
    """-> (list of xyxy boxes, info dict)."""
    if cond == "none":
        return [], {}
    parts = cond.split("-")
    src, sel = parts[0], parts[1]
    m = gt_mask if src == "gt" else nn_mask
    if sel == "whole":
        ys, xs = np.where(m)
        return ([(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))] if len(xs) else []), {}
    tiles = extract_grid_bboxes(m).boxes
    if not tiles:
        return [], {"n_tiles": 0}
    tiles = sorted(tiles, key=lambda b: -tile_density(b, m))  # stable: ties keep grid order
    if sel == "all":
        return tiles, {"n_tiles": len(tiles)}
    if sel == "top4":
        return tiles[:4], {"n_tiles": len(tiles)}
    best = tiles[0]  # == hybrid_inference._pick_best_box (first max in grid order)
    scale, shift = 1.0, 0.0
    for p in parts[2:]:
        if p[0] == "s":
            scale = float(p[1:])
        elif p[0] == "t":
            shift = float(p[1:])
    theta = (zlib.crc32(case.encode()) % 3600) / 3600 * 2 * np.pi
    pb = perturb(best, w, h, scale, shift, theta)
    return [pb], {"n_tiles": len(tiles), "box_iou_vs_oracle": box_iou(pb, best),
                  "box_gt_frac": tile_density(pb, gt_mask) / max(int(gt_mask.sum()), 1)}


@torch.inference_mode()
def run(model, img, text, boxes):
    h, w = img.shape[:2]
    with tempfile.TemporaryDirectory(prefix="boxabl_") as td:
        state = model.init_state(resource_path=build_pseudo_video(img, td, 2))
        kw = dict(inference_state=state, frame_idx=0, text_str=text)
        if boxes:
            kw["boxes_xywh"] = boxes_xyxy_to_xywh_norm(boxes, w, h)
            kw["box_labels"] = torch.ones(len(boxes), dtype=torch.long)
        _, o1 = model.add_prompt(**kw)
        m1 = _extract_mask(o1, h, w)
        probs = o1.get("out_probs") if o1 is not None else None
        maxp = float(probs.max()) if probs is not None and len(probs) else 0.0
        ndet = int(len(probs)) if probs is not None else 0
        m2 = None
        for fi, po in model.propagate_in_video(inference_state=state, start_frame_idx=0,
                                               max_frame_num_to_track=2, reverse=False):
            if fi == 1:
                m2 = _extract_mask(po, h, w)
    return m1, (m2 if m2 is not None else np.zeros_like(m1)), maxp, ndet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--conds", nargs="+", default=DEFAULT_CONDS)
    ap.add_argument("--datasets", nargs="+", default=["CHASE_DB1", "STARE"])
    ap.add_argument("--text", default="Vessel")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run-tag", required=True)
    args = ap.parse_args()
    cfg = MODELS[args.model]
    out = ANALYSIS / f"boxabl2d_{args.model}_{args.run_tag}.json"
    part = out.with_suffix(".partial.json")
    rows = json.load(open(part)) if part.exists() else []
    done = {(r["cond"], r["dataset"], r["case"]) for r in rows}

    model = hybrid_inference.load_finetuned_video_model(cfg["ckpt"], thresh=cfg["thresh"])
    model._get_visual_prompt = types.MethodType(_multi_box_visual_prompt, model)
    # nnU-Net predictions are only read when an nnunet-* condition is requested, so the
    # oracle-derived conditions can run before nnU-Net exists (XCAD); the mask0 slot
    # is then filled with the GT and never used (boxes_for reads it only for src == nnunet).
    need_nn = any(c.startswith("nnunet") for c in args.conds)
    data = {ds: list(iter_dataset(ds, args.limit, "nnunet" if need_nn else "gt")) for ds in args.datasets}
    t0 = time.time()
    for cond in args.conds:
        for ds in args.datasets:
            for case, img, nn_mask, gt in data[ds]:
                if (cond, ds, case) in done:
                    continue
                h, w = gt.shape
                boxes, info = boxes_for(cond, case, nn_mask, gt, w, h)
                try:
                    m1, m2, maxp, ndet = run(model, img, args.text, boxes)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rows.append({"cond": cond, "dataset": ds, "case": case, "oom": True,
                                 "step1_dice": 0.0, "step2_dice": 0.0, "n_boxes": len(boxes)})
                    continue
                d1, _ = dice_iou(m1, gt)
                d2, _ = dice_iou(m2, gt)
                rows.append({"cond": cond, "dataset": ds, "case": case, "step1_dice": d1, "step2_dice": d2,
                             "area1": int(m1.sum()), "area_gt": int(gt.sum()), "max_prob": maxp, "n_det": ndet,
                             "n_boxes": len(boxes),
                             "box_area_frac": float(sum((b[2] - b[0] + 1) * (b[3] - b[1] + 1) for b in boxes) / (h * w)),
                             **info})
            json.dump(rows, open(part, "w"))
            sel = [r for r in rows if r["cond"] == cond and r["dataset"] == ds]
            print(f"{args.model} {cond:16s} {ds:9s} n={len(sel):2d} "
                  f"Step1={np.mean([r['step1_dice'] for r in sel]) * 100:6.2f} "
                  f"Step2={np.mean([r['step2_dice'] for r in sel]) * 100:6.2f} ({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    for r in rows:
        summary.setdefault(f"{r['cond']}|{r['dataset']}", []).append(r)
    summary = {k: {"n": len(v), "step1_dice": float(np.mean([r["step1_dice"] for r in v])) * 100,
                   "step2_dice": float(np.mean([r["step2_dice"] for r in v])) * 100,
                   "n_oom": int(sum(r.get("oom", False) for r in v))} for k, v in summary.items()}
    json.dump({"summary": summary, "config": {**vars(args), **cfg}, "per_case": rows}, open(out, "w"), indent=1)
    part.unlink(missing_ok=True)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
