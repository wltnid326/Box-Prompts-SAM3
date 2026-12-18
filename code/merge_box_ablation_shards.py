"""Merge sharded eval_box_ablation_3d.py outputs into the unsharded file name.
Usage: python merge_box_ablation_shards.py boxabl3d_medsam3v1_cardiac_abl_s3 2
  reads <stem>_sh0.json .. <stem>_sh{n-1}.json  -> <stem>.json (per_unit concatenated)."""
import json, sys
import numpy as np
from project_paths import ANALYSIS
stem, n = sys.argv[1], int(sys.argv[2])
rows, cfgs = [], []
for k in range(n):
    d = json.load(open(ANALYSIS / f"{stem}_sh{k}.json"))
    rows += d["per_unit"]; cfgs.append(d["config"])
keys = [(r["cond"], r["unit"]) for r in rows]
assert len(keys) == len(set(keys)), "duplicate units across shards"
summary = {}
for r in rows:
    summary.setdefault(r["cond"], []).append(r["dice"])
summary = {c: {"n": len(v), "dice_pct": float(np.mean(v)) * 100} for c, v in summary.items()}
json.dump({"summary": summary, "config": {**cfgs[0], "shard": f"merged {n}"}, "per_unit": rows},
          open(ANALYSIS / f"{stem}.json", "w"))
print(f"merged {len(rows)} rows -> {stem}.json")
