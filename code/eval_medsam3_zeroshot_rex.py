"""
B0 for the 3D track: MedSAM3 zero-shot on ReXGroundingCT.

Uses checkpoint_3D_checkpoint8.pt -- MedSAM3's published 3D model. Unlike checkpoint_2D
(detector-only, 1134 keys, no prefix) this one ships all 1465 keys already prefixed, with
a tracker that is 96.1% different from facebook/sam3 base i.e. genuinely medically
trained. So no merge trick is needed here and Step2 is not crippled the way it was in the
2D track.

Protocol mirrors the repo's own medical/evaluation/3d_val.py "training-aligned" path:
pick the GT slice with the largest lesion area, center an N-frame window on it, write the
slices into a pseudo-mp4, prompt with text on the init frame, then propagate forward and
backward. We reuse the repo's own slice_to_rgb / sample_train_like_frames / dice_iou so
the numbers stay comparable to what the paper reports.

  ! The window protocol scores only the sampled slices and uses GT to choose the window
    center. It is the repo's protocol and is therefore the right "MedSAM3 as published"
    baseline, but it is OPTIMISTIC and is NOT directly comparable to a full-volume
    nnU-Net Dice. Use --protocol volume for the comparison against Step 0 / the hybrid.

Prompt modes:
  finding : the actual free-text ReXGroundingCT finding (what the task really asks)
  vocab   : a fixed in-vocabulary concept (default "Lung lesions", from _TRAIN_QUERY_VOCAB)

Source data are only read, never modified.

Usage:
    python eval_medsam3_zeroshot_rex.py --limit 5 --calibrate      # threshold/window sweep
    python eval_medsam3_zeroshot_rex.py --run-tag B0_3D_finding    # full val 50
"""
from project_paths import REX_ROOT, CTRATE_ROOT, MEDICAL_SAM3_REPO, ANALYSIS
import argparse
import json
import sys
import tempfile
from pathlib import Path

import cc3d
import cv2
import nibabel as nib
import numpy as np
import torch

REPO = MEDICAL_SAM3_REPO
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "medical" / "evaluation"))

from medical.evaluation.eval_common import dice_iou, slice_to_rgb  # noqa: E402

_3d_val = __import__("3d_val")
init_frame_from_gt = _3d_val.init_frame_from_gt
sample_train_like_frames = _3d_val.sample_train_like_frames

REX = REX_ROOT
CTRATE = CTRATE_ROOT
CKPT_3D = REPO / "checkpoints" / "checkpoint_3D_checkpoint8.pt"
BPE = REPO / "assets" / "bpe_simple_vocab_16e6.txt.gz"
OUT_DIR = ANALYSIS

# CT is stored in Hounsfield units. slice_to_rgb() min-max normalizes each slice on its
# own raw range, which for raw HU (-1024..3000) leaves soft tissue almost flat. MedSAM3's
# 3D training data (CVPR BiomedSegFM npz) was already intensity-preprocessed, so feeding
# raw HU is not what the model saw. Window first; which window matters, hence --hu-window.
HU_WINDOWS = {
    "none": None,
    "lung": (-1350.0, 150.0),        # standard lung window (WL -600 / WW 1500)
    "mediastinum": (-125.0, 225.0),  # soft tissue (WL 50 / WW 350)
}


def ct_path(case: str) -> Path:
    split, num, series, _recon = case.split("_")
    root = "train_fixed" if split == "train" else "valid_fixed"
    return CTRATE / root / f"{split}_{num}" / f"{split}_{num}_{series}" / f"{case}.nii.gz"


def apply_window(vol: np.ndarray, window) -> np.ndarray:
    if window is None:
        return vol
    lo, hi = window
    return np.clip(vol, lo, hi)


def load_case(case: str, window):
    """Return (imgs[D,H,W] windowed, seg[C,D,H,W] bool) in slice-first order."""
    ct = nib.load(ct_path(case))
    seg = nib.load(REX / "segmentations" / f"{case}.nii.gz")
    imgs = np.asanyarray(ct.dataobj).astype(np.float32)      # (X, Y, Z)
    arr = np.asanyarray(seg.dataobj)                          # (C, X, Y, Z)
    if arr.ndim == 3:
        arr = arr[None]
    imgs = apply_window(imgs, window)
    imgs = np.transpose(imgs, (2, 0, 1))                      # (Z, X, Y) = slice-first
    masks = np.transpose(arr, (0, 3, 1, 2)) > 0               # (C, Z, X, Y)
    return imgs, masks


def run_one(model, imgs, gt3d, query_text, num_stages, stage_stride, protocol,
            box_source="none", pred3d=None):
    """One finding -> (dice, iou, n_frames), None if unusable, or "OOM".

    Lowering score_threshold_detection explodes the NMS candidate set. In 3D it is far worse -- 8 frames x ~1.6k candidates each
    asked for a single 49GiB allocation at thresh=0.1. So OOM is an expected outcome of a
    too-low threshold here, not an accident; catch it and let the sweep continue.
    """
    try:
        return _run_one(model, imgs, gt3d, query_text, num_stages, stage_stride, protocol,
                        box_source, pred3d)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "OOM"


def _run_one(model, imgs, gt3d, query_text, num_stages, stage_stride, protocol,
             box_source="none", pred3d=None):
    D, H, W = imgs.shape
    gt_int = gt3d.astype(np.uint8)
    init_frame = init_frame_from_gt(gt_int, 1)
    if init_frame is None:
        return None

    if protocol == "volume":
        frame_indices, init_local = list(range(D)), init_frame
    else:
        sampled = sample_train_like_frames(D, init_frame, num_stages, stage_stride, None)
        if sampled is None:
            return None
        frame_indices, init_local = sampled

    frames = [slice_to_rgb(imgs, z) for z in frame_indices]
    pred_masks: dict[int, np.ndarray | None] = {}

    with tempfile.TemporaryDirectory(prefix="rex_b0_") as td:
        mp4 = Path(td) / "clip.mp4"
        wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (W, H))
        for fr in frames:
            wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        wr.release()

        with torch.inference_mode():
            st = model.init_state(resource_path=str(mp4))
            kw = dict(inference_state=st, frame_idx=init_local, text_str=query_text)
            if box_source in ("oracle", "nnunet"):
                # ONE normalized xywh box on the init (largest-area) slice -- add_prompt
                # accepts only a single box on the first prompt. `oracle` takes
                # it from the GT (the repo's 3d_val.py `text+gt_bbox` protocol, an upper
                # bound); `nnunet` takes it from Step 0's prediction, using the LARGEST
                # connected component so the choice never consults the GT.
                if box_source == "oracle":
                    src2d = gt3d[init_frame]
                else:
                    src2d = pred3d[init_frame] if pred3d is not None else None
                    if src2d is not None and src2d.any():
                        lab, n = cc3d.connected_components(src2d.astype(np.uint8),
                                                           connectivity=8, return_N=True)
                        if n > 1:
                            sizes = np.bincount(lab.ravel())
                            sizes[0] = 0
                            src2d = lab == int(np.argmax(sizes))
                ys, xs = (np.where(src2d) if src2d is not None else ((), ()))
                if len(xs):
                    h, w = gt3d.shape[1], gt3d.shape[2]
                    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                    kw["boxes_xywh"] = np.array(
                        [[x0 / w, y0 / h, (x1 - x0 + 1) / w, (y1 - y0 + 1) / h]],
                        dtype=np.float32)
                    kw["box_labels"] = torch.ones(1, dtype=torch.long)
            model.add_prompt(**kw)

            def collect(gen):
                for fidx, post_out in gen:
                    if post_out is None:
                        continue
                    m = post_out.get("out_binary_masks")
                    if m is not None and m.shape[0] > 0:
                        mm = np.any(m, axis=0)
                        cur = pred_masks.get(fidx)
                        if cur is None or mm.sum() > cur.sum():
                            pred_masks[fidx] = mm
                    elif fidx not in pred_masks:
                        pred_masks[fidx] = None

            n = len(frames)
            collect(model.propagate_in_video(st, start_frame_idx=0,
                                             max_frame_num_to_track=n, reverse=False))
            collect(model.propagate_in_video(st, start_frame_idx=n - 1,
                                             max_frame_num_to_track=n, reverse=True))

    inter = union = gt_sum = pred_sum = 0
    for li, z in enumerate(frame_indices):
        g = gt3d[z]
        p = pred_masks.get(li)
        if p is None:
            p = np.zeros_like(g)
        elif p.shape != g.shape:
            p = cv2.resize(p.astype(np.uint8), (g.shape[1], g.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        inter += int(np.logical_and(g, p).sum())
        union += int(np.logical_or(g, p).sum())
        gt_sum += int(g.sum())
        pred_sum += int(p.sum())

    dice = (2 * inter / (gt_sum + pred_sum)) if (gt_sum + pred_sum) else 1.0
    iou = (inter / union) if union else 1.0
    return dice, iou, len(frame_indices)


def build_model(ckpt, thresh, img_size=504, verbose=True):
    """
    The published checkpoint_3D was trained at 504x504, NOT the repo's default 1008 --
    rebuilding at 504 matches all 1465 keys with zero shape mismatch, at 1008 four
    global-attention RoPE `freqs_cis` buffers mismatch.
    Those buffers are computed once at construction and never recomputed in forward, so
    running the checkpoint at 1008 silently feeds the ViT 4x the tokens it was trained on.

    The resolution used to be hardcoded in five places in model_builder.py; it is now the
    `img_size` argument of build_sam3_video_model (default 1008, so the 2D-track configs
    are unchanged). Loading prints the shape-mismatch count -- it must be 0.
    """
    from sam3.model_builder import build_sam3_video_model

    m = build_sam3_video_model(
        checkpoint_path=None, load_from_HF=False, bpe_path=str(BPE),
        strict_state_dict_loading=False, training_mode=False,
        device="cuda", compile=False, apply_temporal_disambiguation=True,
        img_size=img_size,
    )
    m.image_size = img_size  # frames are resized to this in init_state
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    msd = m.state_dict()
    mismatch = [k for k, v in sd.items() if k in msd and tuple(msd[k].shape) != tuple(v.shape)]
    for k in mismatch:
        sd.pop(k)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if verbose:
        print(f"[load] img_size={img_size} | {len(sd)} keys | shape-mismatch={len(mismatch)} "
              f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if mismatch:
        print(f"  ! {len(mismatch)} shape mismatches -- resolution does not match the checkpoint", flush=True)
    m.eval()
    m.hotstart_delay = m.hotstart_unmatch_thresh = m.hotstart_dup_thresh = 0
    m.score_threshold_detection = thresh
    m.new_det_thresh = thresh
    return m


def iter_cases(split, limit):
    index = json.load(open(REX / "dataset.json"))
    have = {p.name[:-7] for p in (REX / "segmentations").glob("*.nii.gz")}
    items = [x for x in index[split] if x["name"][:-7] in have]
    items.sort(key=lambda x: x["name"])
    return items[:limit] if limit else items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT_3D))
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prompt-mode", choices=["finding", "vocab"], default="finding")
    ap.add_argument("--vocab-text", default="Lung lesions")
    ap.add_argument("--hu-window", choices=list(HU_WINDOWS), default="lung")
    ap.add_argument("--threshold", type=float, default=0.1,
                    help="score_threshold_detection / new_det_thresh")
    ap.add_argument("--num-stages", type=int, default=8)
    ap.add_argument("--stage-stride", type=int, default=1)
    ap.add_argument("--protocol", choices=["window", "volume"], default="window")
    ap.add_argument("--box-source", choices=["none", "oracle", "nnunet"], default="none",
                    help="oracle = GT bbox (arm: oracle_bbox+MedSAM3); nnunet = Step 0 prediction bbox (arm: nnUNet+MedSAM3)")
    ap.add_argument("--nnunet-pred-dir", default=None,
                    help="nnUNetv2_predict output over the same cases (box-source=nnunet)")
    ap.add_argument("--img-size", type=int, default=504,
                    help="checkpoint_3D was trained at 504; the repo default 1008 mismatches its RoPE")
    ap.add_argument("--run-tag", default="B0_3D")
    ap.add_argument("--calibrate", action="store_true",
                    help="sweep thresholds x HU windows on --limit cases instead of a full run")
    args = ap.parse_args()

    items = iter_cases(args.split, args.limit)
    print(f"[{args.run_tag}] split={args.split} cases={len(items)} "
          f"findings={sum(len(x['findings']) for x in items)} "
          f"ckpt={Path(args.ckpt).name} protocol={args.protocol}")

    if args.calibrate:
        # threshold is only a model attribute and the HU window only touches the data, so
        # build the 9.6GB model ONCE and vary both knobs on it.
        # 0.5 (repo default) detects nothing; 0.1 (the 2D-calibrated value) explodes
        # the candidate set past 49GiB in 3D. Sweep the band in between.
        model = build_model(args.ckpt, 0.1, img_size=args.img_size)

        def sweep(window, thresh, data):
            model.score_threshold_detection = thresh
            model.new_det_thresh = thresh
            ds, oom = [], 0
            for x, imgs, masks in data:
                for fi, text in x["findings"].items():
                    qt = text if args.prompt_mode == "finding" else args.vocab_text
                    r = run_one(model, imgs, masks[int(fi)], qt,
                                args.num_stages, args.stage_stride, args.protocol,
                                args.box_source)
                    if r == "OOM":
                        oom += 1
                    elif r:
                        ds.append(r[0])
            m = float(np.mean(ds)) * 100 if ds else 0.0
            nz = sum(d > 0 for d in ds)
            print(f"  window={window:12s} thresh={thresh:<5} n={len(ds):3d} "
                  f"Dice={m:6.2f}%  nonempty={nz:3d}  OOM={oom}", flush=True)
            return m, oom, len(ds)

        print("\n[stage 1] threshold sweep (window=lung)")
        lung = [(x, *load_case(x["name"][:-7], HU_WINDOWS["lung"])) for x in items]
        best, results = None, {}
        for thresh in (0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15):
            m, oom, n = sweep("lung", thresh, lung)
            results[thresh] = (m, oom)
            if oom == 0 and m > 0 and (best is None or m > results[best][0]):
                best = thresh
        if best is None:
            print("\nno working threshold found -- narrow the range or use fewer frames")
            return
        print(f"\n[stage 2] HU window sweep (thresh={best})")
        del lung
        for window in ("lung", "mediastinum", "none"):
            data = [(x, *load_case(x["name"][:-7], HU_WINDOWS[window])) for x in items]
            sweep(window, best, data)
            del data
        return

    model = build_model(args.ckpt, args.threshold, img_size=args.img_size)
    out = OUT_DIR / f"rex_zeroshot_{args.run_tag}.json"
    part = OUT_DIR / f"rex_zeroshot_{args.run_tag}.partial.json"

    # Shared GPU: another user can take the memory mid-run, and a too-low threshold OOMs
    # on its own. Save after every case and resume from the partial file so a crash
    # costs one case, not the whole sweep -- same idea as run_fives_finetune_resilient.sh.
    rows = json.load(open(part)) if part.exists() else []
    done = {(r["case"], r["finding_idx"]) for r in rows}
    if done:
        print(f"resuming: {len(done)} findings already done")

    n_oom = 0
    for i, x in enumerate(items, 1):
        case = x["name"][:-7]
        todo = [(fi, t) for fi, t in x["findings"].items() if (case, int(fi)) not in done]
        if not todo:
            continue
        imgs, masks = load_case(case, HU_WINDOWS[args.hu_window])
        pred3d = None
        if args.box_source == "nnunet":
            pp = Path(args.nnunet_pred_dir) / f"{case}.nii.gz"
            if pp.exists():
                pred3d = np.transpose(
                    np.asanyarray(nib.load(pp).dataobj), (2, 0, 1)) > 0
        for fi, text in todo:
            qt = text if args.prompt_mode == "finding" else args.vocab_text
            r = run_one(model, imgs, masks[int(fi)], qt,
                        args.num_stages, args.stage_stride, args.protocol,
                        args.box_source, pred3d)
            if r == "OOM":
                n_oom += 1
                continue
            if r is None:
                continue
            d, u, nfr = r
            rows.append({"case": case, "finding_idx": int(fi), "query_text": qt,
                         "dice": d, "iou": u, "n_frames": nfr})
        with open(part, "w") as f:
            json.dump(rows, f)
        ds = [r["dice"] for r in rows]
        print(f"  [{i}/{len(items)}] {case}: running Dice={np.mean(ds)*100:.2f}% "
              f"(n={len(ds)}, OOM={n_oom})", flush=True)

    dices = [r["dice"] for r in rows]
    ious = [r["iou"] for r in rows]
    summary = {
        "run_tag": args.run_tag, "split": args.split, "n_findings": len(dices),
        "n_cases": len(items), "n_oom": n_oom,
        "dice_pct": float(np.mean(dices)) * 100 if dices else 0.0,
        "iou_pct": float(np.mean(ious)) * 100 if ious else 0.0,
        "nonempty": int(sum(d > 0 for d in dices)),
        "config": {k: v for k, v in vars(args).items() if k != "calibrate"},
    }
    print(f"\n{args.run_tag}: n={len(dices)} Dice={summary['dice_pct']:.2f}% "
          f"IoU={summary['iou_pct']:.2f}% nonempty={summary['nonempty']} OOM={n_oom}")
    with open(out, "w") as f:
        json.dump({"summary": summary, "per_finding": rows}, f, indent=2)
    part.unlink(missing_ok=True)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
