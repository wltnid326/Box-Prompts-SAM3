"""
E1-E3 for the 3D tasks (ReXGroundingCT lesions, M&Ms cardiac): how box geometry, the
prompted slice and the distance from it change the box effect.

Same models, thresholds, windows, text and 8-slice window protocol as the main table
the window is always centred on the GT-largest slice, so every condition scores
the SAME slices. Only the prompt changes. Condition spec:

  none                 text only (main-table row; also logs text-only observables for E1)
  nnunet               box from Step 0's prediction on the prompted slice (main-table row)
  oracle               GT box on the prompted slice (main-table row)
  oracle-s{S}          oracle box scaled by S about its centre                (E2: size)
  oracle-t{T}          oracle box shifted by T x its width/height, fixed direction per unit
                                                                               (E2: position)
  {any}@edge           prompt (text, and box if any) on the window slice with the SMALLEST
                       non-empty GT area instead of the largest            (E3: which slice)

--num-stages 24 widens the window (still centred on the largest slice) for the
propagation-distance analysis (E3); per-slice GT/pred/intersection are logged for every
run so Dice can be re-scored by distance from the prompted slice.

Usage (GPU 3):
  python eval_box_ablation_3d.py --model medsam3v1 --task lesion --run-tag abl
"""
import argparse
import json
import tempfile
import time
import zlib
from pathlib import Path

import cc3d
import cv2
import nibabel as nib
import numpy as np
import torch

import eval_medsam3_zeroshot_rex as rex  # puts Medical-SAM3 first on sys.path
from eval_medsam3_zeroshot_rex import CKPT_3D, HU_WINDOWS, build_model, init_frame_from_gt, sample_train_like_frames, slice_to_rgb
from project_paths import ANALYSIS, EXTERNAL_EVAL, MEDSAM3V1_MERGED

PRESETS = {  # main-table settings
    ("medicalsam3", "lesion"): dict(ckpt=str(CKPT_3D), img=504, thresh=0.3, window="lung"),
    ("medsam3v1", "lesion"): dict(ckpt=str(MEDSAM3V1_MERGED), img=1008, thresh=0.2, window="none"),
    ("medicalsam3", "cardiac"): dict(ckpt=str(CKPT_3D), img=504, thresh=0.3),
    ("medsam3v1", "cardiac"): dict(ckpt=str(MEDSAM3V1_MERGED), img=1008, thresh=0.85),
}
REX_PRED = EXTERNAL_EVAL / "ReXGroundingCT_val_pred_final"
MNMS = EXTERNAL_EVAL / "MnMs"
DEFAULT_CONDS = (["none", "nnunet", "oracle"]
                 + [f"oracle-s{s}" for s in (0.5, 0.75, 1.5, 2.0, 3.0)]
                 + [f"oracle-t{t}" for t in (0.25, 0.5, 1.0)]
                 + ["none@edge", "oracle@edge"])


def iter_units(task, limit, stride=1):
    """Yield (unit_id, imgs[Z,H,W], gt3d bool, pred3d bool|None, text, theta_key) per case,
    loading each volume once."""
    if task == "lesion":
        for x in rex.iter_cases("val", limit)[::stride]:
            case = x["name"][:-7]
            yield case, [(f"{case}/{fi}", int(fi), "Lung lesions") for fi in x["findings"]]
    else:
        from cardiac_labels import CANONICAL, QUERY_TEXT
        cases = sorted(p.name[:-7] for p in (MNMS / "gt").glob("*.nii.gz"))
        for case in (cases[:limit] if limit else cases)[::stride]:
            yield case, [(f"{case}/{lab}", lab, QUERY_TEXT[lab]) for lab in CANONICAL]


def load_volume(task, case, window):
    if task == "lesion":
        imgs, masks = rex.load_case(case, HU_WINDOWS[window])
        pp = REX_PRED / f"{case}.nii.gz"
        pred = np.transpose(np.asanyarray(nib.load(pp).dataobj), (2, 0, 1)) > 0 if pp.exists() else None
        return imgs, (lambda k: masks[k]), (lambda k: pred)
    from eval_medsam3_zeroshot_cardiac import load_case as load_cardiac
    imgs, gt = load_cardiac(case, [1.0, 99.0], "mnms")
    pp = MNMS / "pred" / f"{case}.nii.gz"
    pred = np.transpose(np.rint(np.asanyarray(nib.load(pp).dataobj)).astype(np.uint8), (2, 0, 1)) if pp.exists() else None
    return imgs, (lambda k: gt == k), (lambda k: (pred == k) if pred is not None else None)


def bbox(m2d):
    ys, xs = np.where(m2d)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None


def largest_cc(m2d):
    lab, n = cc3d.connected_components(m2d.astype(np.uint8), connectivity=8, return_N=True)
    if n <= 1:
        return m2d
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(np.argmax(sizes))


def perturb(box, w, h, scale=1.0, shift=0.0, theta=0.0):
    """Same rule as eval_box_ablation_2d.perturb (identity at scale 1, shift 0)."""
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


def parse(cond):
    base, _, where = cond.partition("@")
    parts = base.split("-")
    src, scale, shift = parts[0], 1.0, 0.0
    for p in parts[1:]:
        if p[0] == "s":
            scale = float(p[1:])
        elif p[0] == "t":
            shift = float(p[1:])
    return src, scale, shift, (where or "largest")


@torch.inference_mode()
def run_unit(model, imgs, gt3d, pred3d, text, cond, unit, num_stages):
    src, scale, shift, where = parse(cond)
    D, H, W = imgs.shape
    largest = init_frame_from_gt(gt3d.astype(np.uint8), 1)
    if largest is None:
        return None
    sampled = sample_train_like_frames(D, largest, num_stages, 1, None)
    if sampled is None:
        return None
    frame_indices, init_local = sampled
    if where == "edge":
        areas = [int(gt3d[z].sum()) for z in frame_indices]
        pos = [i for i, a in enumerate(areas) if a > 0]
        init_local = min(pos, key=lambda i: (areas[i], abs(i - init_local)))
    z0 = frame_indices[init_local]

    info = {"prompt_z": int(z0), "prompt_local": int(init_local), "largest_z": int(largest),
            "gt_area_prompt": int(gt3d[z0].sum())}
    kw_box = None
    if src in ("oracle", "nnunet"):
        if src == "oracle":
            b = bbox(gt3d[z0])
        else:
            m = pred3d[z0] if pred3d is not None else None
            b = bbox(largest_cc(m)) if m is not None and m.any() else None
        if b is not None:
            ob = bbox(gt3d[z0])
            theta = (zlib.crc32(unit.encode()) % 3600) / 3600 * 2 * np.pi
            b = perturb(b, W, H, scale, shift, theta) if (scale != 1.0 or shift != 0.0) else b
            x0, y0, x1, y1 = b
            kw_box = np.array([[x0 / W, y0 / H, (x1 - x0 + 1) / W, (y1 - y0 + 1) / H]], dtype=np.float32)
            g = gt3d[z0]
            info.update(box_iou_vs_oracle=box_iou(b, ob), box_gt_frac=float(g[y0:y1 + 1, x0:x1 + 1].sum() / max(g.sum(), 1)),
                        box_area_frac=float((x1 - x0 + 1) * (y1 - y0 + 1) / (H * W)))
        info["has_box"] = kw_box is not None

    frames = [slice_to_rgb(imgs, z) for z in frame_indices]
    pred = {}
    with tempfile.TemporaryDirectory(prefix="boxabl3d_") as td:
        mp4 = Path(td) / "clip.mp4"
        wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (W, H))
        for fr in frames:
            wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        wr.release()
        st = model.init_state(resource_path=str(mp4))
        kw = dict(inference_state=st, frame_idx=init_local, text_str=text)
        if kw_box is not None:
            kw["boxes_xywh"] = kw_box
            kw["box_labels"] = torch.ones(1, dtype=torch.long)
        _, o = model.add_prompt(**kw)
        probs = o.get("out_probs") if o is not None else None
        m0 = o.get("out_binary_masks") if o is not None else None
        info["prompt_max_prob"] = float(probs.max()) if probs is not None and len(probs) else 0.0
        info["prompt_n_det"] = int(len(probs)) if probs is not None else 0
        info["prompt_pred_area"] = int(np.any(m0, axis=0).sum()) if m0 is not None and len(m0) else 0

        def collect(gen):  # same rule as eval_medsam3_zeroshot_rex._run_one
            for fidx, po in gen:
                if po is None:
                    continue
                m = po.get("out_binary_masks")
                if m is not None and m.shape[0] > 0:
                    mm = np.any(m, axis=0)
                    cur = pred.get(fidx)
                    if cur is None or mm.sum() > cur.sum():
                        pred[fidx] = mm
                elif fidx not in pred:
                    pred[fidx] = None

        n = len(frames)
        collect(model.propagate_in_video(st, start_frame_idx=0, max_frame_num_to_track=n, reverse=False))
        collect(model.propagate_in_video(st, start_frame_idx=n - 1, max_frame_num_to_track=n, reverse=True))

    per = []
    for li, z in enumerate(frame_indices):
        g = gt3d[z]
        p = pred.get(li)
        if p is None:
            p = np.zeros_like(g)
        elif p.shape != g.shape:
            p = cv2.resize(p.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        per.append((int(z) - int(z0), int(g.sum()), int(p.sum()), int(np.logical_and(g, p).sum())))
    gs, ps, it = (sum(r[i] for r in per) for i in (1, 2, 3))
    dice = 2 * it / (gs + ps) if (gs + ps) else 1.0
    return {"dice": dice, "n_frames": len(per), "per_slice": per, **info}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["medicalsam3", "medsam3v1"], required=True)
    ap.add_argument("--task", choices=["lesion", "cardiac"], required=True)
    ap.add_argument("--conds", nargs="+", default=DEFAULT_CONDS)
    ap.add_argument("--num-stages", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--case-stride", type=int, default=1, help="every k-th case (sorted), for the long cardiac set")
    ap.add_argument("--shard", default="0/1", help="k/n: run only cases with (index after stride) %% n == k; "
                    "merge shard outputs with merge_box_ablation_shards.py")
    ap.add_argument("--run-tag", required=True)
    args = ap.parse_args()
    sk, sn = map(int, args.shard.split("/"))
    cfg = PRESETS[(args.model, args.task)]
    out = ANALYSIS / f"boxabl3d_{args.model}_{args.task}_{args.run_tag}.json"
    part = out.with_suffix(".partial.json")
    rows = json.load(open(part)) if part.exists() else []
    done = {(r["cond"], r["unit"]) for r in rows}

    model = build_model(cfg["ckpt"], cfg["thresh"], img_size=cfg["img"])
    t0, n_oom = time.time(), 0
    for ci, (case, units) in enumerate(iter_units(args.task, args.limit, args.case_stride), 1):
        if (ci - 1) % sn != sk:
            continue
        todo = [(c, u) for c in args.conds for u in units if (c, u[0]) not in done]
        if not todo:
            continue
        imgs, gt_of, pred_of = load_volume(args.task, case, cfg.get("window"))
        for cond, (unit, key, text) in todo:
            try:
                r = run_unit(model, imgs, gt_of(key), pred_of(key), text, cond, unit, args.num_stages)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                n_oom += 1
                rows.append({"cond": cond, "unit": unit, "oom": True, "dice": 0.0})
                continue
            if r is not None:
                rows.append({"cond": cond, "unit": unit, "text": text, **r})
        json.dump(rows, open(part, "w"))
        if ci % 10 == 0:
            print(f"  [{ci}] {case} rows={len(rows)} OOM={n_oom} ({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    for r in rows:
        summary.setdefault(r["cond"], []).append(r["dice"])
    summary = {k: {"n": len(v), "dice_pct": float(np.mean(v)) * 100} for k, v in summary.items()}
    for k, v in summary.items():
        print(f"{args.model} {args.task} {k:16s} n={v['n']:4d} Dice={v['dice_pct']:6.2f}")
    json.dump({"summary": summary, "config": {**vars(args), **cfg}, "per_unit": rows}, open(out, "w"))
    part.unlink(missing_ok=True)
    print(f"saved -> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
