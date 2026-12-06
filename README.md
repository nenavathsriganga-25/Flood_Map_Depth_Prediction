# Flood Map Depth Prediction – Adyar River, Chennai

**Predicting how deep a flood will be at every 10 m of the Adyar River in a few seconds, instead of running a 1–2 hour HEC-RAS simulation.**

| | |
|---|---|
| **Best model** | Physics-guided (PG) model |
| **Test error** | MAE **0.19 m**, RMSE **0.62 m** on 20 unseen floods (best deep learning: MAE 1.00 m) |
| **Speed** | **2–3 seconds** per flood map vs **1–2 hours** for HEC-RAS |
| **Also predicts** | Where it floods: extent agreement with HEC-RAS CSI **0.92** |

**Project:** Physics-Informed AI Applications for Flood Simulation (OELP, IIT Palakkad)
**Students:** N. Sri Ganga, J. Krishna Sai | **Mentors:** B. Sridharan, Abhinandan SP

![HEC-RAS depth vs physics-guided prediction for an unseen flood](docs/images/pg_year1_plan1.png)
*An unseen test flood (Year 1 Plan 1): HEC-RAS depth, physics-guided prediction, error map, and flood-extent agreement.*

---

## Contents
1. [The problem](#1-the-problem)
2. [The data](#2-the-data)
3. [What we did, step by step](#3-what-we-did-step-by-step)
4. [How the physics-guided model works](#4-how-the-physics-guided-model-works)
5. [Results](#5-results)
6. [Data quality findings](#6-data-quality-findings)
7. [Repository structure](#7-repository-structure)
8. [How to run](#8-how-to-run)
9. [Limitations and next steps](#9-limitations-and-next-steps)

---

## 1. The problem

Chennai has flooded repeatedly (1943, 1976, 1985, 1998, 2002, 2005, 2015), and the Adyar River overflowed in December 2015. For evacuation and planning, what matters is **how deep** the water will be at each location, not just where it floods.

A 2D hydraulic model such as **HEC-RAS** computes this accurately, but each run takes **1–2 hours**. That is too slow for early warning or for testing many scenarios.

**Goal:** given a flood's discharge hydrograph, predict the HEC-RAS depth at every pixel in seconds.

## 2. The data

- **100 HEC-RAS 2D simulations** of the Adyar River: **10 hydrograph years × 10 discharge plans**. Each plan scales that year's hydrograph by a multiplier.
- Each result is a **depth map of 2445 × 1552 pixels at 10 m** (EPSG:32644). NoData (−9999) means dry.
- The data is **split by year**, so every test flood is a hydrograph the model has never seen:

| Split | Hydrograph years | Floods | Used for |
|---|---|---|---|
| Training | 3, 4, 6, 7, 8, 9, 10 | 70 | Building the models |
| Validation | 5 | 10 | Every setting and model choice |
| Test | 1, 2 | 20 | Final score only (5,032,334 pixels) |

**Metrics:** MAE and RMSE in metres, over every valid pixel of the test floods.

## 3. What we did, step by step

### Step 1 – Average depth by segmentation (`segmentation/`)
Flood-map images were segmented by colour (OpenCV, with a k-means colour palette) into depth bands (< 0.5 m, 0.5–1 m, 1–2 m, 2–3 m, > 3 m). From the binary mask of each band we computed the **average depth** per map and per band, and predicted it for a new discharge by interpolating between training floods.

![Segmentation: classified flood map, binary mask and extracted region](docs/images/segmentation_result.png)

**Limitation:** this gives one average value per band, not the depth at each pixel. So we moved to pixel-wise prediction.

### Step 2 – DeepLabV3, pixel-wise depth
DeepLabV3 (MobileNetV3-Large backbone) was adapted from segmentation to **regression**: one depth value per pixel. Inputs: x, y coordinates and log peak discharge; 256 × 256 patches; full rasters predicted with a sliding window.

### Step 3 – U-Net, improved
A U-Net (encoder–decoder with skip connections) keeps more spatial detail. An improved version (v2) used more training patches and epochs. It was the best deep learning model, at **MAE 1.00 m**.

![DeepLabV3 prediction vs HEC-RAS](docs/images/deeplab_year1_plan1.png)
*DeepLabV3 on the same test flood: it predicts almost the same depth everywhere.*

### Why the deep learning models failed
For Year 1 Plan 1, HEC-RAS depths range from **0 to 10.3 m**, but DeepLabV3 predicted only **1.0–1.5 m** everywhere. We found four reasons:

1. **No terrain information.** Depth is set by the ground elevation, but the inputs were only coordinates and discharge.
2. **BatchNorm with batch size 1.** Each patch was normalised by itself, which erased the discharge input (DeepLabV3).
3. **Coarse output.** DeepLabV3 works at 1/16 resolution (160 m), too coarse for river channels and banks.
4. **Inconsistent simulations** in the data (see section 6).

### Step 4 – Physics-guided (PG) model
Key observation: **all 100 simulations share the same terrain**, so **depth = water surface − ground**. We recover the ground from the training simulations and predict the water surface for a new flood (details in section 4). **MAE 0.19 m**, about five times better than U-Net.

### Step 5 – PG + AI
U-Net and DeepLabV3 were trained to **correct** the PG prediction. Both made the validation error worse (0.113 m → 0.134 m and 0.121 m). The remaining error comes from differences in hydrograph shape, and only five consistent training years are available to learn it. **PG alone is the final model.**

## 4. How the physics-guided model works

The PG model is **not a trained neural network**. It combines the training simulations with one physical relation:

> **depth = water surface − ground**

For every pixel:

1. **Recover the ground (done once).** The largest training flood (Year 7 Plan 1) covers the most area. At each pixel, its depth tells us how far the ground lies below its water surface: **ground = −depth**, taking that water surface as zero. Other training floods fill in pixels it did not reach.
2. **Find each training flood's water level:** water level = depth + ground.
3. **Estimate the new flood's water level:** blend the training floods' water levels, giving more weight to floods with similar **peak discharge and flood volume**.
4. **Subtract:** depth = water level − ground. Zero or below means the pixel is **dry**, so the flood extent comes out of the model too.

![How the ground is recovered from the flood maps](docs/images/pg_ground_recovery.png)

**Worked example at one pixel:** ground = −3.0 m. Training floods at 2,000 and 2,500 m³/s have water levels of −1.2 m and −0.5 m here. For a new flood of 2,200 m³/s the water level is about −0.9 m, so **depth = −0.9 − (−3.0) = 2.1 m**.

![Worked example of a PG prediction at one pixel](docs/images/pg_prediction_example.png)

**Why interpolate water surfaces instead of depths?** Depth jumps at the flood edge, but the water surface is smooth. Averaging depths spreads water onto ground that should be dry; interpolating the water surface keeps the flood edge in the right place.

**Inputs for a new flood:** only its **peak discharge and flood volume**, from the hydrograph. Only three settings were tuned, all on the validation year: the weighting width, which faulty training floods to exclude, and the wet/dry threshold.

## 5. Results

All models are scored on the same **5,032,334 HEC-RAS pixels** of the 20 unseen test floods.

| Model | MAE (m) | RMSE (m) |
|---|---|---|
| DeepLabV3 | 1.177 | 1.835 |
| DeepLabV3 (improved) | 1.254 | 1.788 |
| U-Net | 1.096 | 1.640 |
| U-Net v2 | 1.003 | 1.484 |
| **Physics-guided (PG)** | **0.192** | **0.616** |

![Test MAE and RMSE by model](docs/images/results_mae_rmse.png)

**Accurate at every depth.** U-Net v2 overestimated shallow water and badly underestimated deep water (MAE 3.40 m above 5 m). PG stays between 0.13 and 0.41 m in every range.

![MAE by depth range](docs/images/depthwise_mae.png)

- On the **18 physically consistent** test floods: **MAE 0.139 m, RMSE 0.265 m**.
- Most consistent test floods are within **0.01–0.07 m**.
- **Flood extent** predicted without the HEC-RAS mask: CSI **0.92** (consistent floods).

## 6. Data quality findings

An audit of all 100 simulations (`audit_dataset.py`) found:

| Finding | Cases |
|---|---|
| High discharge but very small flooded area (likely incomplete runs) | Year 1 Plans 9–10, Year 6 Plan 1 |
| Flooded areas inconsistent with the discharge files | Years 8 and 9 |
| Identical rasters despite different discharges | Year 9 Plans 3 and 4 |

The audit also confirmed that all rasters align pixel-for-pixel, and that the simulations share one terrain. These cases are **reported, not silently removed**: test results are given for all 20 floods and for the 18 consistent ones.

## 7. Repository structure

```
├── segmentation/        # Step 1: colour segmentation of flood maps and average depth
├── prepare_dataset.py, organize_files.py, add_discharge_csv.py   # dataset preparation
├── validate_rasters.py  # raster checks (size, CRS, NoData, alignment)
├── audit_dataset.py     # audit of all 100 simulations
├── train_deeplab.py, train_unet.py, train_unet_improved.py, train_unet_v3.py
├── evaluate_full_rasters.py, evaluate_unet_full_rasters.py,
│   evaluate_deeplab_improved_full_rasters.py, evaluate_depth_ranges*.py, diagnose_deeplab.py
├── pg_common.py         # physics-guided model: ground recovery + water-surface interpolation
├── train_pg.py          # PG + AI correction networks (U-Net / DeepLabV3)
├── evaluate_pg.py       # test evaluation, maps and depth-wise errors
├── README_PG.md         # detailed run guide for the PG pipeline
├── *.ipynb              # result notebooks; PG_Results_Demo.ipynb = pixel-wise demo
├── metadata/            # case list, raster validation, audit results
├── splits/              # train / validation / test cases
├── dataset/raw/discharge/   # hydrograph CSVs
├── dataset/raw/images/      # flood-depth visualisations
├── outputs/             # metrics, training histories, comparison images
└── docs/images/         # figures used in this README
```

**Not included:** the HEC-RAS depth rasters (~9 GB), the cached PG features and the trained checkpoints, because of their size. Place the rasters in `dataset/raw/dem/Year<Y>/Plan<P>_dem.tif` to run the code.

## 8. How to run

**Requirements:** Python 3.10, NumPy, pandas, SciPy, rasterio, Matplotlib, PyTorch, Torchvision, Jupyter. The segmentation notebook also uses OpenCV, scikit-learn and seaborn.

```bash
python audit_dataset.py                    # check all rasters, flag inconsistent cases
python pg_common.py                        # build the PG model and tune it on the validation year
python evaluate_pg.py --model baseline     # evaluate PG on the 20 test floods
jupyter notebook PG_Results_Demo.ipynb     # pixel-wise demo: HEC-RAS vs PG at any pixel
```

Optional PG + AI: `python train_pg.py --model unet` (or `--model deeplab`), then `python evaluate_pg.py --model unet`.

## 9. Limitations and next steps

- This is a **physics-guided surrogate**, not a physics-informed neural network: it uses depth = water surface − ground, but not the shallow-water equations.
- It is specific to this river reach, and cannot flood pixels that never flooded in any training simulation.
- **Next steps:**
  - Verify and re-run the inconsistent HEC-RAS cases.
  - Export the HEC-RAS terrain and water-surface rasters, and add physical constraints.
  - Retry PG + AI with more consistent hydrograph years.

## Tech stack

HEC-RAS 2D · Python · NumPy · SciPy · pandas · rasterio / GDAL · PyTorch · Torchvision · OpenCV · scikit-learn · Matplotlib · Jupyter
