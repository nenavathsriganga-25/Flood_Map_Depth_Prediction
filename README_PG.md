# Physics-guided flood-depth models: run guide (MacBook Air M3, 8 GB)

## New files (copy all four into `~/Downloads/Flood_Depth_Prediction/`)
| File | Purpose |
|---|---|
| `audit_dataset.py` | Read-only check of all 100 rasters and all existing predictions → `metadata/case_audit.csv`, `metadata/prediction_alignment_audit.csv` |
| `pg_common.py` | Shared code. `python pg_common.py` builds the Stage-A features (training rasters only) and selects their settings on Year 5 |
| `train_pg.py` | Trains the residual U-Net (`--model unet`) or DeepLabV3 (`--model deeplab`) |
| `evaluate_pg.py` | Test evaluation, GeoTIFFs, images, depth-wise errors, selected pixels, comparison with the 4 old models |

Nothing existing is modified or deleted. New outputs go only to
`dataset/processed/pg_features/` and `outputs/pg/`.

## Commands
```bash
cd ~/Downloads/Flood_Depth_Prediction
conda activate flood_env
conda install -y scipy          # only new dependency (skip if already installed)

# 0. back up the metadata folder (the audit adds two new CSVs to it)
cp -r metadata metadata_backup_$(date +%Y%m%d)

# 1. audit every raster + every old prediction (~5 min; add --check-txt to re-verify TIF==TXT)
python audit_dataset.py 2>&1 | tee outputs/audit_log.txt

# 2. Stage A: pseudo-terrain + discharge interpolation, tuned on Year 5 (~5-10 min, ~2 GB RAM)
python pg_common.py 2>&1 | tee outputs/stage_a_log.txt

# 3. test Stage A alone (no neural network) and compare with the old models (~3 min)
python evaluate_pg.py --model baseline 2>&1 | tee outputs/eval_baseline_log.txt

# 4. residual U-Net  (MPS GPU is used automatically; add --device cpu if MPS errors)
python train_pg.py --model unet 2>&1 | tee outputs/train_pg_unet_log.txt
python evaluate_pg.py --model unet 2>&1 | tee outputs/eval_pg_unet_log.txt

# 5. residual DeepLabV3
python train_pg.py --model deeplab 2>&1 | tee outputs/train_pg_deeplab_log.txt
python evaluate_pg.py --model deeplab 2>&1 | tee outputs/eval_pg_deeplab_log.txt

# 6. one table of everything
python evaluate_pg.py --compare
```
If memory gets tight during training, close other apps or use `--batch 4`.

## What to send back
`outputs/*_log.txt`, `metadata/case_audit.csv`, `metadata/prediction_alignment_audit.csv`,
`dataset/processed/pg_features/stage_a_validation_grid.csv`,
`outputs/pg/*/overall_metrics.csv`, `depth_range_metrics.csv`, `per_case_metrics.csv`,
`selected_pixels.csv`, `outputs/pg/*/metrics/training_history.csv`, and 2-3 comparison PNGs.

## Metrics reported
* **MAE_m / RMSE_m**: on HEC-RAS valid pixels (same pixels the old evaluators used, so directly comparable).
* **MAE_union_m / RMSE_union_m**: on pixels wet in HEC-RAS *or* predicted wet; dry counts as 0 m. This scores the independently predicted flood extent.
* **extent_CSI**: hits / (hits + false wet + missed).
* `all_20` and `consistent_18`: the second excludes Year1 Plan9/10, which fail the physical audit. Report both.
