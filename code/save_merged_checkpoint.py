"""
Save the merged checkpoint (medically fine-tuned Detector + facebook/sam3 base Tracker,
see hybrid_inference.load_video_model's docstring) to a plain state_dict .pt file, so it
can be used as `model.checkpoint_path` for Full hybrid fine-tuning (sam3.model_builder.
build_sam3_video_model loads it via _video_state_dict_from_checkpoint_file, which accepts
either a raw state_dict or {"model": state_dict}, with weights_only=True).
"""
from project_paths import MEDICAL_SAM3_MERGED
import torch
from hybrid_inference import load_video_model

OUT_PATH = str(MEDICAL_SAM3_MERGED)

model = load_video_model()
sd = model.state_dict()
torch.save(sd, OUT_PATH)
print(f"saved {len(sd)} keys -> {OUT_PATH}")
