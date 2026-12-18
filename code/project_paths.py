"""All paths in one place. Every root can be overridden with an environment variable."""
import os
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


PROJ = Path(__file__).resolve().parents[1]
ANALYSIS = PROJ / "results"

NNUNET_DATA = _env_path("NNUNET_DATA", str(PROJ / "nnUNet_data"))
NNUNET_RAW = NNUNET_DATA / "raw"
EXTERNAL_EVAL = NNUNET_DATA / "external_eval"

# Read-only source data.
RAW_DATASETS = _env_path("RAW_DATASETS", str(PROJ / "raw_datasets"))
REX_ROOT = _env_path("REX_ROOT", str(RAW_DATASETS / "ReXGroundingCT"))
CTRATE_ROOT = _env_path("CTRATE_ROOT", str(RAW_DATASETS / "CT-RATE" / "dataset"))

# Model code.
MEDICAL_SAM3_REPO = _env_path("MEDICAL_SAM3_REPO", str(PROJ / "Medical-SAM3"))  # @ 4164d26 + patches/
MEDSAM3_REPO = _env_path("MEDSAM3_REPO", str(PROJ / "MedSAM3"))  # @ 84f4311
BPE = MEDSAM3_REPO / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"

# Weights (Hugging Face cache, pinned revisions).
HF_HUB = _env_path("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
SAM3_BASE_REV = "3c879f39826c281e95690f02c7821c4de09afae7"
MEDSAM3V1_LORA_REV = "f579e37e4db9f2c7e85a133b7970d59907e36fec"
SAM3_BASE_CKPT = HF_HUB / "models--facebook--sam3" / "snapshots" / SAM3_BASE_REV / "sam3.pt"
MEDSAM3V1_LORA = HF_HUB / "models--lal-Joey--MedSAM3_v1" / "snapshots" / MEDSAM3V1_LORA_REV / "best_lora_weights.pt"
MEDSAM3V1_LORA_CONFIG = MEDSAM3_REPO / "configs" / "full_lora_config.yaml"

# Medical-SAM3 2D detector + facebook/sam3 base tracker (built by save_merged_checkpoint.py).
MEDICAL_SAM3_MERGED = _env_path("MEDICAL_SAM3_MERGED", str(MEDICAL_SAM3_REPO / "checkpoints" / "merged_detector_medical_tracker_base.pt"))

# LoRA merged into the detector + facebook/sam3 base tracker, as one standard 1465-key
# SAM3 video state dict (built by build_medsam3v1_merged_checkpoint.py).
MEDSAM3V1_MERGED = MEDSAM3_REPO / "checkpoints" / "medsam3v1_merged_sam3.pt"


def check_exists(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("missing: " + ", ".join(missing))


if __name__ == "__main__":
    for k, v in sorted(globals().items()):
        if isinstance(v, Path):
            print(f"{k:24s} {'OK ' if v.exists() else '-- '} {v}")
