# When and How Should Box Prompts Be Used with Text-Prompted Medical Segmentation Models?

Code and per-case results for the paper. Two SAM3-based medical models (Medical-SAM3, MedSAM3-v1) are run zero-shot with text only, with a box from nnU-Net, and with an oracle box that we also scale, shift, multiply and move across slices.

**Not included:** images, ground-truth masks and model weights. Get them from their original providers. The boxes are not stored as files: the code computes them from the masks.

## Check the paper's numbers (no GPU, no datasets)
```bash
pip install numpy scipy nibabel matplotlib
cd code
python check_paper_tables.py     # Table 2, gains in Tables 4, 6 and 7
python analyze_case_gain.py      # Table 3 (by text-only Dice)
python analyze_box_ablation.py   # confidence intervals, harm rates, gate (Tables 4-6, 8)
python patient_ci.py             # patient-level confidence intervals (Tables 4 and 6, Section 5.3)
python plot_box_degradation.py   # Figure 3 -> figures/
```

## Contents
| Folder | What it holds |
|---|---|
| `code/` | dataset conversion, inference, box experiments, analysis. All paths are set in `project_paths.py` or with environment variables |
| `results/` | one JSON per run: settings, and Dice per image, finding or structure |
| `patches/` | our changes to Medical-SAM3 (504-pixel 3D input, memory use, training fixes). Covered by the SAM License, included as `SAM_LICENSE.txt` |

## Fine-tuning runs (Appendix B)
Medical-SAM3 fine-tuned on FIVES, scored on CHASE_DB1 and STARE. The epochs were chosen on these test sets, so the values are optimistic; the paper does not use them in the main comparison.

| File | Run |
|---|---|
| `finetune_medicalsam3_fives_ep4_nnunetbox.json` | best FIVES epoch, nnU-Net box |
| `finetune_medicalsam3_drive_ep1_nnunetbox.json` | one further epoch on DRIVE, nnU-Net box |
| `finetune_medicalsam3_drive_ep1_textonly.json` | same model, text only |

`step1` is the detector output and `step2` the tracker output; Dice is a fraction (0-1). The zero-shot values they are compared with are in `medicalsam3_hybrid_zs_Vessel.json`.

## Rerun the experiments
**1. Model code**
```bash
git clone https://github.com/AIM-Research-Lab/Medical-SAM3 && cd Medical-SAM3
git checkout 4164d26 && git apply ../patches/medical-sam3_4164d26.patch && cd ..
git clone https://github.com/Joey-S-Liu/MedSAM3 && git -C MedSAM3 checkout 84f4311
```
**2. Weights.** Put `checkpoint_2D.pt` and `checkpoint_3D_checkpoint8.pt` (Hugging Face `ChongCong/Medical-SAM3`) in `Medical-SAM3/checkpoints/`. Download `facebook/sam3` (access on request) and `lal-Joey/MedSAM3_v1` to the Hugging Face cache. Then, in `code/`, run `python save_merged_checkpoint.py` and `python build_medsam3v1_merged_checkpoint.py`.

**3. Data.** FIVES, CHASE_DB1, STARE, DRIVE, DCA1, XCAD, ReXGroundingCT with CT-RATE, ACDC, M&Ms. Set `RAW_DATASETS`, `REX_ROOT` and `CTRATE_ROOT`, then run the `convert_*` and `prep_*` scripts. `python project_paths.py` shows which paths exist.

**4. nnU-Net (Step 0).** Train one model per task with nnU-Net v2 (fold 0): `2d` for vessels, `3d_fullres` for lesions and cardiac MRI. Predict the test images into `nnUNet_data/external_eval/<dataset>/pred`, and the lesion task into `nnUNet_data/external_eval/ReXGroundingCT_val_pred_final`.

**5. Box experiments** (one GPU)
```bash
for m in medicalsam3 medsam3v1; do
  python eval_box_ablation_2d.py --model $m --run-tag abl
  python eval_box_ablation_3d.py --model $m --task lesion  --run-tag abl
  python eval_box_ablation_3d.py --model $m --task cardiac --run-tag abl_s3 --case-stride 3
  python eval_box_ablation_3d.py --model $m --task lesion  --run-tag prop24 --num-stages 24 --conds none oracle
done
```
For XCAD add `--datasets XCAD` and `--run-tag xcad_gt` or `xcad_nn`; the `config` block of each result file lists the conditions. The main comparison uses `eval_hybrid_v1.py`, `eval_medsam3_zeroshot_rex.py` and `eval_medsam3_zeroshot_cardiac.py`; their settings are in the result files too.

## Use of AI tools
The experiment and analysis scripts were written with the help of Claude (Anthropic); the authors checked the code and the results.

## License
- `code/`: MIT License (`LICENSE`).
- `patches/`: changes to SAM3 code, under the SAM License (`patches/SAM_LICENSE.txt`).
- `results/`: non-commercial research use, with the dataset terms in `DATA_TERMS.md`.

## Versions
- v1.0.1: adds `patient_ci.py` and its output, and the Appendix B fine-tuning results.
- v1.0.0: first release.

## Citation
The paper reference will be added when it is published.
