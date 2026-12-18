"""
Step 0 -> Step 1 -> Step 2 hybrid inference.

Mechanism (verified against Medical-SAM3/medical/evaluation/3d_val.py, the repo's own
reference usage of build_sam3_video_model + init_state/add_prompt/propagate_in_video):
  Step 0: nnU-Net predicts mask_0 (done separately, loaded from disk here)
  Step 1: build a 2-frame pseudo-video (the same image duplicated), prompt frame 0 with
          text="Vessel" + grid-tile boxes from mask_0 (bbox_extraction.py) -> mask_1
  Step 2: propagate_in_video from frame 0 -> frame 1. SAM3's memory attention treats
          frame 0's mask_1 as memory context and produces frame 1's mask self-refined
          through the Tracker/Memory path -> mask_2 (final)

Both frames are the literal same image, so mask_2 is a self-refinement of mask_1, not a
real temporal prediction (this is the RFMedSAM2-style trick, applied via SAM3's own
video/tracking machinery instead of a bespoke fusion module).
"""
from project_paths import MEDICAL_SAM3_REPO, SAM3_BASE_CKPT
import random
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

_REPO_ROOT = MEDICAL_SAM3_REPO
for _p in (_REPO_ROOT, _REPO_ROOT / "sam3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
sys.path.insert(0, str(Path(__file__).parent))

from sam3.model_builder import build_sam3_video_model  # noqa: E402
from bbox_extraction import extract_grid_bboxes  # noqa: E402

CHECKPOINT = str(_REPO_ROOT / "checkpoints" / "checkpoint_2D.pt")


def build_pseudo_video(image_rgb: np.ndarray, tmp_dir: str, n_frames: int = 2) -> str:
    """Write the same image n_frames times into an mp4, matching 3d_val.py's approach
    of feeding SAM3's video pipeline a short clip instead of a real video file."""
    h, w = image_rgb.shape[:2]
    mp4_path = str(Path(tmp_dir) / "pseudo.mp4")
    writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (w, h))
    for _ in range(n_frames):
        writer.write(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    writer.release()
    return mp4_path


def boxes_xyxy_to_xywh_norm(boxes_xyxy, w, h):
    out = []
    for (x0, y0, x1, y1) in boxes_xyxy:
        out.append([x0 / w, y0 / h, (x1 - x0 + 1) / w, (y1 - y0 + 1) / h])
    return np.array(out, dtype=np.float32)


BASE_SAM3_CKPT = str(SAM3_BASE_CKPT)


def load_video_model():
    """
    checkpoint_2D.pt (Medical-SAM3, medically fine-tuned) has ZERO 'tracker.*' keys --
    it is a Detector-only checkpoint, so the Tracker/Memory path (Step 2) would be
    randomly initialized if loaded alone. facebook/sam3's base sam3.pt (gated, approved
    2026-08-19) has the full 1465-key state dict (1156 detector + 309 tracker) already
    correctly prefixed with 'detector.'/'tracker.' -- confirmed by direct inspection.

    Merge strategy: load the full base sam3.pt first (gives real trained tracker
    weights), then override the 'detector.*' keys with checkpoint_2D.pt's medically
    fine-tuned weights (remapped 'detector.<key>' -- verified all 1134 keys match the
    model's 1156 expected detector.* keys 1:1). Net effect: medically fine-tuned
    Detector (Step 1) + generically trained (not medical) Tracker/Memory (Step 2).
    """
    model = build_sam3_video_model(
        checkpoint_path=None,
        load_from_HF=False,
        strict_state_dict_loading=False,
        training_mode=False,
        device="cuda",
        compile=False,
        apply_temporal_disambiguation=True,
    )

    base_sd = torch.load(BASE_SAM3_CKPT, map_location="cpu", weights_only=False)
    medsam_ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    medsam_detector = {f"detector.{k}": v for k, v in medsam_ckpt["model"].items()}

    merged = dict(base_sd)
    merged.update(medsam_detector)  # override detector.* with medical fine-tune, keep tracker.* from base

    missing, unexpected = model.load_state_dict(merged, strict=False)
    n_tracker = len([k for k in merged if k.startswith("tracker.")])
    n_detector_from_medsam = len(medsam_detector)
    print(f"[load_video_model] loaded {n_tracker} base tracker weights + "
          f"{n_detector_from_medsam} medically fine-tuned detector weights "
          f"({len(missing)} missing, {len(unexpected)} unexpected)")

    model.eval()
    model.hotstart_delay = 0
    model.hotstart_unmatch_thresh = 0
    model.hotstart_dup_thresh = 0
    # Calibrated thresholds (defaults 0.5/0.7 give Dice=0 on vessels; 0.0 OOMs from
    # candidate explosion in NMS). 0.1 is the verified working value for this task.
    model.score_threshold_detection = 0.1
    model.new_det_thresh = 0.1
    return model


FINETUNED_CKPT = None


def load_finetuned_video_model(checkpoint_path: str = FINETUNED_CKPT, thresh: float = 0.1):
    """
    Load the FIVES-finetuned Full hybrid checkpoint --
    unlike load_video_model(), no merge is needed: this single checkpoint already has
    jointly-trained detector.*/tracker.* weights (strict_state_dict_loading=True loads
    cleanly, verified: 0 missing/unexpected keys against build_sam3_video_model's fresh
    module graph).

    Also loads the MedSAM3-v1 merged checkpoint (LoRA folded into the detector + base
    tracker, 1465 keys, build_medsam3v1_merged_checkpoint.py); `thresh` replaces the
    Medical-SAM3-calibrated 0.1 when a recalibrated value is passed (default unchanged).
    """
    model = build_sam3_video_model(
        checkpoint_path=checkpoint_path,
        load_from_HF=False,
        strict_state_dict_loading=True,
        training_mode=False,
        device="cuda",
        compile=False,
        apply_temporal_disambiguation=True,
    )
    model.eval()
    model.hotstart_delay = 0
    model.hotstart_unmatch_thresh = 0
    model.hotstart_dup_thresh = 0
    model.score_threshold_detection = thresh
    model.new_det_thresh = thresh
    return model


def _pick_best_box(boxes, mask0):
    """
    add_prompt()'s initial visual prompt only accepts exactly one box (hard assert in
    _get_visual_prompt) -- true multi-box fusion for the *initial* prompt isn't
    supported by this API. Interim workaround: pick the single grid-tile box with the
    most foreground pixels (most locally informative), and revisit true multi-box
    fusion separately (e.g. per-box independent passes + mask union, or a refinement-
    prompt call after the first inference) once this baseline mechanism is confirmed
    working end to end.
    """
    best, best_count = None, -1
    for (x0, y0, x1, y1) in boxes:
        count = mask0[y0:y1 + 1, x0:x1 + 1].sum()
        if count > best_count:
            best, best_count = (x0, y0, x1, y1), count
    return best


def _pick_center_box(boxes, image_hw):
    """Pick the grid-tile box whose center is closest to the image center."""
    h, w = image_hw
    cy, cx = h / 2.0, w / 2.0
    best, best_dist = None, float("inf")
    for (x0, y0, x1, y1) in boxes:
        bx, by = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        dist = (bx - cx) ** 2 + (by - cy) ** 2
        if dist < best_dist:
            best, best_dist = (x0, y0, x1, y1), dist
    return best


def _pick_box(boxes, mask0, image_hw, strategy: str = "best", rng=None):
    """
    strategy: "best" (current default -- highest vessel-pixel density tile),
    "random" (uniformly random qualifying tile), "center" (tile closest to image center)
    -- diagnostic comparison of how much the specific box choice matters, since SAM3's
    detector uses global attention rather than hard-cropping to the box.
    """
    if strategy == "best":
        return _pick_best_box(boxes, mask0)
    elif strategy == "random":
        rng = rng or random
        return rng.choice(boxes)
    elif strategy == "center":
        return _pick_center_box(boxes, image_hw)
    elif strategy == "none":
        # text-only: no box at all, nnU-Net not consulted for prompting (still runs mask0
        # upstream, just unused here) -- tests whether nnU-Net's involvement matters at all,
        # as opposed to which of its candidate tiles gets picked.
        return None
    else:
        raise ValueError(f"unknown box strategy: {strategy}")


@torch.inference_mode()
def run_hybrid(model, image_rgb: np.ndarray, mask0: np.ndarray, text_prompt: str = "Vessel",
               box_strategy: str = "best", rng=None):
    """Returns dict with mask_1 (Step 1, Detector) and mask_2 (Step 2, Tracker/Memory)."""
    h, w = image_rgb.shape[:2]
    result = extract_grid_bboxes(mask0)
    best_box = _pick_box(result.boxes, mask0, (h, w), strategy=box_strategy, rng=rng) if result.boxes else None

    with tempfile.TemporaryDirectory(prefix="hybrid_") as td:
        mp4_path = build_pseudo_video(image_rgb, td, n_frames=2)
        state = model.init_state(resource_path=mp4_path)

        prompt_kwargs = dict(inference_state=state, frame_idx=0, text_str=text_prompt)
        if best_box is not None:
            boxes_norm = boxes_xyxy_to_xywh_norm([best_box], w, h)
            prompt_kwargs["boxes_xywh"] = boxes_norm
            prompt_kwargs["box_labels"] = torch.ones(1, dtype=torch.long)

        _frame_idx, step1_out = model.add_prompt(**prompt_kwargs)
        mask_1 = _extract_mask(step1_out, h, w)

        mask_2 = None
        for frame_idx, post_out in model.propagate_in_video(
            inference_state=state, start_frame_idx=0, max_frame_num_to_track=2, reverse=False
        ):
            if frame_idx == 1:
                mask_2 = _extract_mask(post_out, h, w)

    return {
        "mask_1": mask_1,
        "mask_2": mask_2,
        "n_tile_boxes_found": len(result.boxes),
        "n_boxes_used_as_prompt": 1 if best_box is not None else 0,
        "bbox_skipped_area_ratio": result.skipped_area_ratio,
    }


@torch.inference_mode()
def run_hybrid_blank_memory(model, image_rgb: np.ndarray, mask0: np.ndarray, text_prompt: str = "Vessel"):
    """
    Diagnostic variant (zero-mask / blank-memory test): frame 0 is an all-black image
    instead of the real photo, so add_prompt() naturally yields an ~empty detection
    there (no vessel-like content to find) -- a genuine "no prior state" memory seed,
    without hand-patching internal tensors. Frame 1 is the real image. Compares the
    Tracker's frame-1 output when memory starts truly empty vs. our normal setup
    (frame 0 = real image duplicate, memory = a real detection).
    """
    h, w = image_rgb.shape[:2]
    blank = np.zeros_like(image_rgb)

    with tempfile.TemporaryDirectory(prefix="hybrid_blank_") as td:
        mp4_path = str(Path(td) / "pseudo.mp4")
        writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (w, h))
        writer.write(cv2.cvtColor(blank, cv2.COLOR_RGB2BGR))
        writer.write(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        writer.release()

        state = model.init_state(resource_path=mp4_path)
        _frame_idx, step0_out = model.add_prompt(inference_state=state, frame_idx=0, text_str=text_prompt)
        mask_blank0 = _extract_mask(step0_out, h, w)

        mask_frame1 = None
        for frame_idx, post_out in model.propagate_in_video(
            inference_state=state, start_frame_idx=0, max_frame_num_to_track=2, reverse=False
        ):
            if frame_idx == 1:
                mask_frame1 = _extract_mask(post_out, h, w)

    return {"mask_blank_seed": mask_blank0, "mask_frame1_from_blank_memory": mask_frame1}


@torch.inference_mode()
def run_hybrid_point_correction(model, image_rgb: np.ndarray, mask0: np.ndarray, text_prompt: str = "Vessel",
                                 use_box: bool = True):
    """
    Diagnostic variant ("Option B" -- forced per-frame correction while KEEPING memory).

    add_prompt(text_str=..., boxes_xywh=...) calls self.reset_state() every time (verified
    in sam3_video_inference.py:862-863) -- so re-calling it on frame 1 would just discard
    frame 0's memory and reproduce Step1, not "propagation + fresh correction". The API's
    actual mechanism for correcting a frame WITHOUT wiping accumulated Tracker memory is
    add_tracker_new_points (reached via add_prompt(points=..., point_labels=..., obj_id=...))
    -- it hits the "existing object, for refinement" branch, keeps tracker_state, and
    explicitly re-runs the memory encoder for the corrected frame. This is the
    Sam3VideoInferenceWithInstanceInteractivity class's real per-frame correction path.

    We approximate nnU-Net's box-guidance on frame 1 as a single positive point at the
    center of the same grid-tile box used for the frame-0 prompt (box->point isn't exposed
    at this API layer without reaching into tracker internals; a center point is the
    documented, supported primitive here).
    """
    h, w = image_rgb.shape[:2]
    result = extract_grid_bboxes(mask0)
    best_box = _pick_best_box(result.boxes, mask0) if result.boxes else None

    with tempfile.TemporaryDirectory(prefix="hybrid_ptcorr_") as td:
        mp4_path = build_pseudo_video(image_rgb, td, n_frames=2)
        state = model.init_state(resource_path=mp4_path)

        prompt_kwargs = dict(inference_state=state, frame_idx=0, text_str=text_prompt)
        if use_box and best_box is not None:
            boxes_norm = boxes_xyxy_to_xywh_norm([best_box], w, h)
            prompt_kwargs["boxes_xywh"] = boxes_norm
            prompt_kwargs["box_labels"] = torch.ones(1, dtype=torch.long)

        _frame_idx, step1_out = model.add_prompt(**prompt_kwargs)
        mask_1 = _extract_mask(step1_out, h, w)
        obj_ids = step1_out.get("out_obj_ids")

        # add_tracker_new_points requires "cached_frame_outputs" to already exist
        # (asserted in _build_tracker_output) -- i.e. normal propagation must run at
        # least once before a correction click is valid, matching the real interactive
        # workflow (propagate, then the user/nnU-Net corrects what propagation produced).
        mask_2 = None
        for frame_idx, post_out in model.propagate_in_video(
            inference_state=state, start_frame_idx=0, max_frame_num_to_track=2, reverse=False
        ):
            if frame_idx == 1:
                mask_2 = _extract_mask(post_out, h, w)

        mask_corrected = None
        if best_box is not None and obj_ids is not None and len(obj_ids) > 0:
            obj_id = int(obj_ids[0])
            x0, y0, x1, y1 = best_box
            cx, cy = (x0 + x1) / 2.0 / w, (y0 + y1) / 2.0 / h
            _frame_idx2, corr_out = model.add_prompt(
                inference_state=state,
                frame_idx=1,
                obj_id=obj_id,
                points=[[cx, cy]],
                point_labels=[1],
            )
            mask_corrected = _extract_mask(corr_out, h, w)

    return {
        "mask_1": mask_1,
        "mask_2": mask_2,
        "mask_corrected": mask_corrected,
        "obj_id_used": None if mask_corrected is None else int(obj_ids[0]),
    }


def _extract_mask(out, h, w):
    if out is None:
        return np.zeros((h, w), dtype=bool)
    masks = out.get("out_binary_masks")
    if masks is None or masks.shape[0] == 0:
        return np.zeros((h, w), dtype=bool)
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()
    m = np.any(masks, axis=0)
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return m
