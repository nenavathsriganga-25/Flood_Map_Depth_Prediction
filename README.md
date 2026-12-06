# Flood Map Depth Prediction – Adyar River, Chennai

Predicting HEC-RAS flood depth at every 10 m pixel for a new discharge, in seconds instead of hours.

**Project:** Physics-Informed AI Applications for Flood Simulation (OELP, IIT Palakkad)
**Students:** N. Sri Ganga, J. Krishna Sai
**Mentors:** B. Sridharan, Abhinandan SP

---

## Problem

Chennai has flooded repeatedly (1943, 1976, 1985, 1998, 2002, 2005, 2015), and the Adyar River overflowed in December 2015. For evacuation and planning, what matters is **how deep** the water will be at each location. A 2D hydraulic model such as HEC-RAS answers this accurately, but each flood map takes **1–2 hours** to compute.

**Goal:** given a flood's discharge hydrograph, predict the HEC-RAS depth at every pixel, and where it floods, in a few seconds.

## Data

- **100 HEC-RAS 2D simulations** of the Adyar River: 10 hydrograph years × 10 discharge plans (each plan scales the year's hydrograph by a multiplier).
- Each result is a depth raster of **2445 × 1552 pixels** at **10 m** resolution (EPSG:32644, NoData = −9999 for dry pixels).
- **Year-wise split**, so every test flood is unseen:

| Split | Hydrograph years | Floods |
|---|---|---|
| Training | 3, 4, 6, 7, 8, 9, 10 | 70 |
| Validation | 5 | 10 |
| Test | 1, 2 | 20 |

Evaluation metrics: **MAE** and **RMSE** in metres, over every valid pixel of the test floods (5,032,334 pixels).

## Approach

1. **Average depth by segmentation** (`segmentation/`). Flood-map images were segmented by colour (OpenCV, k-means colour palette) into depth classes (0.25–0.5, 0.5–1, 1–2, 2–3, >3 m) to compute average depth per map and per class. This gives a summary, but not the depth at each pixel.
2. **DeepLabV3 (MobileNetV3-Large).** Pixel-wise depth regression on 256 × 256 patches, with inputs x, y and log peak discharge.
3. **U-Net.** An encoder–decoder with skip connections for finer spatial detail; an improved version (v2) used more patches and epochs.
4. **Diagnosis.** Both networks predicted nearly constant depths (e.g. 1.0–1.5 m where HEC-RAS ranges 0–10 m), for four reasons:
   - The inputs contained **no terrain information**, which is what controls depth.
   - **BatchNorm with batch size 1** normalised each patch by itself, erasing the discharge input (DeepLabV3).
   - DeepLabV3's **1/16-resolution** features cannot show pixel-level detail.
   - Some simulations are **physically inconsistent** (see *Data quality*).
5. **Physics-guided (PG) model.** All 100 runs share one terrain, and
   **depth = water surface − ground**.
   - **Ground:** recovered from the training depth maps, using the largest training flood as reference (ground = −depth relative to its water surface).
   - **New flood:** interpolate the water surface at each pixel from the training floods with the most similar peak discharge and flood volume, then subtract the ground. A result ≤ 0 means dry, so **the flood extent is predicted too**, without the HEC-RAS mask.
   - No neural-network training: only three settings (weighting width, excluded faulty floods, wet/dry threshold) were chosen on the validation year.
6. **PG + AI.** U-Net and DeepLabV3 were trained to correct the PG prediction. Both made the validation error worse (0.113 m → 0.134 m and 0.121 m), so PG alone is the final model.

## Results (20 unseen test floods)

| Model | MAE (m) | RMSE (m) |
|---|---|---|
| DeepLabV3 | 1.177 | 1.835 |
| DeepLabV3 (improved) | 1.254 | 1.788 |
| U-Net | 1.096 | 1.640 |
| U-Net v2 | 1.003 | 1.484 |
| **Physics-guided (PG)** | **0.192** | **0.616** |

- On the 18 physically consistent test floods: **MAE 0.139 m, RMSE 0.265 m**.
- PG error stays **0.13–0.41 m in every depth range** (U-Net v2: up to 3.40 m for depths above 5 m).
- Predicted flood extent matches HEC-RAS with **CSI 0.92** (consistent floods).
- A full flood map takes **2–3 seconds**, compared with 1–2 hours for HEC-RAS.

## Data quality

An audit of all 100 simulations (`audit_dataset.py`) found:

- **Year 1 Plans 9–10 and Year 6 Plan 1:** high discharge but very small flooded area, so likely incomplete runs.
- **Years 8 and 9:** flooded areas inconsistent with their discharge files.
- **Year 9 Plans 3 and 4:** identical rasters despite different discharges.

These are reported separately, never silently removed.

## Repository structure

```
├── prepare_dataset.py, organize_files.py, add_discharge_csv.py   # dataset preparation
├── validate_rasters.py                                          # raster checks
├── audit_dataset.py                                             # audit of all 100 simulations
├── train_deeplab.py, train_unet.py, train_unet_improved.py, train_unet_v3.py
├── evaluate_full_rasters.py, evaluate_unet_full_rasters.py,
│   evaluate_deeplab_improved_full_rasters.py, evaluate_depth_ranges*.py, diagnose_deeplab.py
├── pg_common.py      # physics-guided model (ground recovery + water-surface interpolation)
├── train_pg.py       # PG + AI residual networks (U-Net / DeepLabV3)
├── evaluate_pg.py    # test evaluation, maps, depth-wise errors
├── README_PG.md      # detailed run guide for the PG pipeline
├── *.ipynb           # result notebooks; PG_Results_Demo.ipynb = pixel-wise demo
├── segmentation/     # Step 1: colour-based segmentation of flood maps (OpenCV, k-means), masks and average depth
├── metadata/         # case list, raster validation, audit results
├── splits/           # train / validation / test cases
├── dataset/raw/discharge/   # hydrograph CSVs
├── dataset/raw/images/      # flood-depth visualisations
└── outputs/          # metrics, training histories, comparison images
```

## Not included

The HEC-RAS depth rasters (~9 GB), the cached PG features and the trained model checkpoints are **not in this repository** because of their size. Place the rasters in `dataset/raw/dem/Year<Y>/Plan<P>_dem.tif` to run the code.

## How to run

Requirements: Python 3.10, NumPy, pandas, SciPy, rasterio, Matplotlib, PyTorch, Torchvision, Jupyter (segmentation also uses OpenCV, scikit-learn and seaborn).

```bash
python audit_dataset.py                    # check all rasters, flag inconsistent cases
python pg_common.py                        # build the PG model (ground, water surfaces) and tune on validation
python evaluate_pg.py --model baseline     # evaluate PG on the 20 test floods
jupyter notebook PG_Results_Demo.ipynb     # pixel-wise demo: HEC-RAS vs PG at any pixel
```

PG + AI (optional): `python train_pg.py --model unet` or `--model deeplab`, then `python evaluate_pg.py --model unet`.

## Limitations and next steps

- It is a **physics-guided surrogate**, not a physics-informed neural network: it uses depth = water surface − ground, but not the shallow-water equations.
- It is specific to this river reach, and cannot flood pixels that never flooded in any training simulation.
- **Next:** verify and re-run the inconsistent HEC-RAS cases, export the HEC-RAS terrain and water-surface rasters, and retry PG + AI with more consistent hydrograph years.
