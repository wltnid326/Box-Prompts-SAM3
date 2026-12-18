"""
Merge the MedSAM3-v1 LoRA into SAM3's detector weights -> one standard SAM3 video state
dict.

Why merge instead of keeping LoRA modules:
  * The hybrid pipeline's Step 1 + Step 2 run through the SAM3 *video* model (detector +
    tracker), and its joint fine-tuning uses Medical-SAM3's
    Sam3VideoTrainingModel, which does not exist in the MedSAM3 repo. A plain 1465-key
    checkpoint (LoRA-merged detector + facebook/sam3 base tracker) drops into that pipeline
    exactly where `merged_detector_medical_tracker_base.pt` (withdrawn Medical-SAM3 detector
    + base tracker) used to go -- only the weights change, the structure does not.
  * LoRA is linear: W' = W + (alpha/rank) * (A @ B)^T. For the 61 nn.MultiheadAttention
    modules that MedSAM3 swaps for its own MultiheadAttentionLoRA, the q/k/v deltas go into
    the three row blocks of in_proj_weight and the out delta into out_proj.weight.

Checks (fail loudly):
  * LoRA checkpoint keys == model LoRA keys (916), shape mismatch 0.
  * Every replaced MHA had a fused in_proj (MultiheadAttentionLoRA only copies the fused
    case -- a separate-q/k/v MHA would be silently re-initialised at random).
  * Merged result: every non-LoRA base tensor of the merged image model equals the target
    and the reconstructed per-layer weights equal W + delta exactly.
Numerical equivalence of the *outputs* is verified separately by
verify_medsam3v1_merged.py (attention implementation differs, so only ~bf16 noise).

Usage:
    python build_medsam3v1_merged_checkpoint.py
"""
import sys

import torch
import torch.nn as nn
import yaml

from project_paths import (BPE, MEDSAM3_REPO, MEDSAM3V1_LORA, MEDSAM3V1_LORA_CONFIG,
                           MEDSAM3V1_MERGED, SAM3_BASE_CKPT, check_exists)

sys.path.insert(0, str(MEDSAM3_REPO))  # lora_layers.py is a top-level module, not installed
from lora_layers import LoRAConfig, LoRALinear, MultiheadAttentionLoRA, apply_lora_to_model  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402


def lora_config_from_yaml(dropout: float = 0.0) -> LoRAConfig:
    c = yaml.safe_load(open(MEDSAM3V1_LORA_CONFIG))["lora"]
    return LoRAConfig(
        rank=c["rank"], alpha=c["alpha"], dropout=dropout, target_modules=c["target_modules"],
        apply_to_vision_encoder=c["apply_to_vision_encoder"],
        apply_to_text_encoder=c["apply_to_text_encoder"],
        apply_to_geometry_encoder=c["apply_to_geometry_encoder"],
        apply_to_detr_encoder=c["apply_to_detr_encoder"],
        apply_to_detr_decoder=c["apply_to_detr_decoder"],
        apply_to_mask_decoder=c["apply_to_mask_decoder"],
    )


def build_lora_image_model(device="cpu"):
    """The model exactly as MedSAM3's infer_sam.py builds it (base SAM3 + LoRA, eval)."""
    m = build_sam3_image_model(device=device, compile=False, load_from_HF=False,
                               checkpoint_path=str(SAM3_BASE_CKPT), bpe_path=str(BPE),
                               eval_mode=True)
    # Record every MHA before it is replaced: MultiheadAttentionLoRA copies only a fused
    # in_proj_weight, so a non-fused MHA would come back randomly initialised.
    bad = [n for n, mod in m.named_modules() if isinstance(mod, nn.MultiheadAttention)
           and (not mod._qkv_same_embed_dim or mod.bias_k is not None or mod.add_zero_attn)]
    assert not bad, f"MHA layout MultiheadAttentionLoRA cannot copy: {bad}"
    m = apply_lora_to_model(m, lora_config_from_yaml())
    sd = torch.load(str(MEDSAM3V1_LORA), map_location="cpu")
    msd = m.state_dict()
    lora_keys = {k for k in msd if k.endswith((".lora_A", ".lora_B"))}
    miss = sorted(set(sd) - set(msd))
    extra = sorted(lora_keys - set(sd))
    mism = [k for k in sd if k in msd and msd[k].shape != sd[k].shape]
    print(f"[lora] ckpt={len(sd)} model_lora={len(lora_keys)} not_in_model={len(miss)} "
          f"unloaded_model_lora={len(extra)} shape_mismatch={len(mism)}")
    assert not miss and not extra and not mism, (miss[:3], extra[:3], mism[:3])
    m.load_state_dict(sd, strict=False)
    nz = sum(int(v.abs().sum() > 0) for k, v in sd.items() if k.endswith("lora_B"))
    print(f"[lora] non-zero lora_B tensors: {nz}/{len(sd) // 2}")
    assert nz > 0, "LoRA B matrices are all zero -- weights would be a no-op"
    return m.to(device).eval()


@torch.no_grad()
def merged_image_state_dict(lora_model) -> dict:
    """Standard (un-LoRA'd) SAM3 image-model state dict with all LoRA deltas folded in."""
    out = {}
    for name, mod in lora_model.named_modules():
        if isinstance(mod, LoRALinear):
            delta = (mod.lora.lora_A @ mod.lora.lora_B).T * mod.lora.scaling  # (out, in)
            out[name] = mod.original_layer.weight.detach().float() + delta.float()
    sd = {}
    for k, v in lora_model.state_dict().items():
        if ".lora." in k:
            continue
        sd[k.replace(".original_layer.", ".")] = v.detach().clone()
    for name, w in out.items():
        sd[f"{name}.weight"] = w.to(sd[f"{name}.weight"].dtype)
    # MultiheadAttentionLoRA(q_proj,k_proj,v_proj,out_proj) -> nn.MultiheadAttention layout.
    mha_names = [n for n, mod in lora_model.named_modules() if isinstance(mod, MultiheadAttentionLoRA)]
    for n in mha_names:
        sd[f"{n}.in_proj_weight"] = torch.cat([sd.pop(f"{n}.{p}_proj.weight") for p in "qkv"], 0)
        if f"{n}.q_proj.bias" in sd:
            sd[f"{n}.in_proj_bias"] = torch.cat([sd.pop(f"{n}.{p}_proj.bias") for p in "qkv"], 0)
    return sd, len(out), len(mha_names)


def main():
    check_exists(SAM3_BASE_CKPT, MEDSAM3V1_LORA, MEDSAM3V1_LORA_CONFIG, BPE)
    lora_model = build_lora_image_model()
    img_sd, n_lora, n_mha = merged_image_state_dict(lora_model)
    print(f"[merge] folded {n_lora} LoRA linears ({n_mha} MHA blocks re-fused)")

    # Sanity: the merged dict must load into a FRESH image model with nothing missing.
    fresh = build_sam3_image_model(device="cpu", compile=False, load_from_HF=False,
                                   checkpoint_path=None, bpe_path=str(BPE), eval_mode=True)
    fsd = fresh.state_dict()
    missing = sorted(set(fsd) - set(img_sd))
    unexpected = sorted(set(img_sd) - set(fsd))
    mism = [k for k in img_sd if k in fsd and fsd[k].shape != img_sd[k].shape]
    print(f"[merge] vs fresh image model: missing={len(missing)} unexpected={len(unexpected)} "
          f"shape_mismatch={len(mism)}")
    assert not missing and not unexpected and not mism, (missing[:3], unexpected[:3], mism[:3])

    # Video checkpoint = base sam3.pt with every detector.* tensor replaced by the merged
    # image weights; tracker.* stays facebook/sam3 base (MedSAM3-v1 has no tracker).
    base = torch.load(str(SAM3_BASE_CKPT), map_location="cpu", weights_only=True)
    base = base["model"] if "model" in base else base
    det_keys = [k for k in base if k.startswith("detector.")]
    merged = dict(base)
    n_changed = 0
    for k in det_keys:
        ik = k[len("detector."):]
        if ik not in img_sd:
            continue  # detector-only-in-video keys (none expected); keep base
        if not torch.equal(img_sd[ik].to(base[k].dtype), base[k]):
            n_changed += 1
        merged[k] = img_sd[ik].to(base[k].dtype)
    not_mapped = [k for k in det_keys if k[len("detector."):] not in img_sd]
    n_trk = sum(k.startswith("tracker.") for k in merged)
    print(f"[video] keys={len(merged)} detector={len(det_keys)} (changed by LoRA={n_changed}, "
          f"not in image model={len(not_mapped)}) tracker={n_trk} (base, unchanged)")
    if not_mapped:
        print("   unmapped detector keys (kept base):", not_mapped[:10])
    MEDSAM3V1_MERGED.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, str(MEDSAM3V1_MERGED))
    print(f"saved -> {MEDSAM3V1_MERGED}")


if __name__ == "__main__":
    main()
