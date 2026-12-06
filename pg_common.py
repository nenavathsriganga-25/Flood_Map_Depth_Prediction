"""
pg_common.py - shared code for the physics-guided (PG) flood-depth models.

Key physical fact used here (verified with audit_dataset.py):
all 100 HEC-RAS cases share ONE terrain. Therefore, for any two cases a, b

    depth_a - depth_b = WSE_a - WSE_b          (terrain cancels)

and the water-surface difference is spatially smooth. The high-frequency
spatial detail of every depth map is the terrain, which the old models
(inputs x, y, Q only) had to memorise from coordinates.

Stage A (no neural network, training cases only):
  1. Build a pseudo-terrain T(p) = z(p) - WSE_ref(p) from the TRAINING depth
     rasters (largest-extent case as reference, extended case by case).
  2. For every training case k store H_k(p) = WSE_k(p) - WSE_ref(p)
     = depth_k + T on wet pixels, smoothly extended to dry pixels and capped
     at T - eps where the case is known to be dry.
  3. For a new discharge, interpolate H in log(peak Q) (local-linear kernel
     regression across training cases) and return the signed depth
     s = H - T.  depth = max(s, 0); wet where depth > threshold.
     -> predicts depth AND flood extent with no ground-truth mask.

Stage B (U-Net or DeepLabV3): a residual network that corrects Stage A,
conditioned on hydrograph features. Its last layer is zero-initialised, so
at epoch 0 it reproduces Stage A exactly and can only be kept if it improves
validation error.

Nothing derived from validation or test rasters is ever used as a model
input. Validation (Year 5) is used for model / hyper-parameter selection only.

Run `python pg_common.py` to build and cache the Stage-A features.
"""

from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import time

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

try:
    import rasterio
    HAVE_RASTERIO = True
except ImportError:  # read-only fallback (used only for offline testing)
    HAVE_RASTERIO = False
    import tifffile

PROJECT = Path(__file__).resolve().parent
METADATA_FILE = PROJECT / "metadata" / "dataset.csv"
AUDIT_FILE = PROJECT / "metadata" / "case_audit.csv"
SPLITS_DIR = PROJECT / "splits"
DISCHARGE_DIR = PROJECT / "dataset" / "raw" / "discharge"
FEATURE_DIR = PROJECT / "dataset" / "processed" / "pg_features"
PG_OUT = PROJECT / "outputs" / "pg"

NODATA = -9999.0
PATCH = 256
CROP_PAD = 64
DEPTH_BINS = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0),
              (5.0, np.inf)]
BIN_LABELS = ["0-0.5m", "0.5-1m", "1-2m", "2-3m", "3-5m", ">5m"]
SIGNED_CLIP = 3.0          # normalised signed-depth clip for inputs
DRY_EPS = 0.001            # m, cap for extended WSE on known-dry pixels


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------

def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def resolve_path(value):
    """Resolve metadata paths such as 'Flood_Depth_Prediction/dataset/...'
    (forward or back slashes) relative to this project folder."""
    p = Path(str(value).strip().replace("\\", "/")).expanduser()
    if p.is_absolute():
        return p
    parts = p.parts
    if parts and parts[0] == PROJECT.name:
        p = Path(*parts[1:])
    return PROJECT / p


def read_raster(path):
    """Return depth (float32, NoData->0), valid mask, and georeferencing.

    valid = finite & != NoData & >= 0 (same definition as the old scripts).
    """
    path = Path(path)
    if HAVE_RASTERIO:
        with rasterio.open(path) as src:
            band = src.read(1, masked=True)
            arr = np.asarray(band.filled(NODATA), dtype=np.float32)
            valid = ~np.ma.getmaskarray(band)
            nodata = src.nodata
            geo = {
                "transform": src.transform,
                "crs": src.crs,
                "nodata": nodata,
                "profile": src.profile.copy(),
                "shape": (src.height, src.width),
            }
    else:
        arr = tifffile.imread(path).astype(np.float32)
        nodata = NODATA
        valid = np.ones(arr.shape, bool)
        geo = {"transform": None, "crs": None, "nodata": nodata,
               "profile": None, "shape": arr.shape}
    valid &= np.isfinite(arr)
    if nodata is not None:
        valid &= arr != np.float32(nodata)
    valid &= arr >= 0
    depth = np.where(valid, arr, 0.0).astype(np.float32)
    return depth, valid, geo


def write_geotiff(path, array, geo, description="Predicted flood depth (m)"):
    """Write a real compressed GeoTIFF (the old U-Net evaluator wrote ASCII
    grids with a .tif extension because it copied the AAIGrid profile)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not HAVE_RASTERIO:
        np.save(path.with_suffix(".npy"), array)
        return
    h, w = array.shape
    profile = {
        "driver": "GTiff", "height": h, "width": w, "count": 1,
        "dtype": "float32", "nodata": NODATA, "crs": geo["crs"],
        "transform": geo["transform"], "compress": "deflate",
        "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(np.float32), 1)
        dst.set_band_description(1, description)


def norm_xy(shape):
    """Full-raster coordinate channels (same convention as train_deeplab.py:
    x: -1 (west) .. 1 (east), y: 1 (north) .. -1 (south))."""
    h, w = shape
    x = (np.arange(w, dtype=np.float32) / max(w - 1, 1)) * 2.0 - 1.0
    y = 1.0 - (np.arange(h, dtype=np.float32) / max(h - 1, 1)) * 2.0
    return x, y


# ----------------------------------------------------------------------
# Case table, splits, audit flags, hydrograph features
# ----------------------------------------------------------------------

def hydrograph_features(year, plan, discharge_dir=DISCHARGE_DIR):
    """Peak, volume and duration of the plan hydrograph (hourly CSV,
    column 1+plan, values from row 4). Hydrograph shape matters: Year1 Plan1
    and Year5 Plan1 have similar peaks (1996 vs 1880 m3/s) but flood
    316,873 vs 231,187 pixels."""
    df = pd.read_csv(Path(discharge_dir) / f"Year{year}.csv",
                     header=None, skiprows=3)
    q = pd.to_numeric(df[1 + plan], errors="coerce").dropna().to_numpy(float)
    if len(q) == 0:
        raise ValueError(f"No discharge values for Year{year} Plan{plan}")
    peak = float(q.max())
    return {
        "peak": peak,
        "log_peak": float(np.log1p(peak)),
        "log_volume": float(np.log1p(q.sum() * 3600.0)),   # m3
        "dur50_h": float((q >= 0.5 * peak).sum()),
        "hydro_hours": float(len(q)),
    }


def load_case_table():
    meta = pd.read_csv(METADATA_FILE)
    meta["year"] = meta["year"].astype(int)
    meta["plan"] = meta["plan"].astype(int)
    split = {}
    for name in ("train", "val", "test"):
        s = pd.read_csv(SPLITS_DIR / f"{name}.csv")
        for y, p in zip(s["year"].astype(int), s["plan"].astype(int)):
            split[(y, p)] = name
    meta["split"] = [split.get((y, p), "unused")
                     for y, p in zip(meta.year, meta.plan)]
    meta["tif"] = [str(resolve_path(v)) for v in meta["dem_path"]]
    hf = [hydrograph_features(y, p) for y, p in zip(meta.year, meta.plan)]
    for k in hf[0]:
        meta[k] = [h[k] for h in hf]
    bad = np.abs(meta["peak"] - meta["peak_discharge"]) > 0.05
    if bad.any():
        raise ValueError("Peak discharge in metadata disagrees with CSV for "
                         f"{meta.loc[bad, ['year', 'plan']].values.tolist()}")
    if AUDIT_FILE.exists():
        audit = pd.read_csv(AUDIT_FILE)[["year", "plan", "flags"]]
        meta = meta.merge(audit, on=["year", "plan"], how="left")
        meta["flags"] = meta["flags"].fillna("")
    else:
        log("WARNING: metadata/case_audit.csv not found - run "
            "audit_dataset.py first. No case will be excluded.")
        meta["flags"] = ""
    return meta


def has_flag(flags, names):
    f = set(str(flags).split(";")) if isinstance(flags, str) else set()
    return bool(f & set(names))


BROKEN_FLAGS = ["nonmonotonic_extent", "duplicate_raster_different_q"]
YEAR_FLAGS = ["year_discharge_inconsistent"]
POLICIES = {
    "none": [],
    "broken": BROKEN_FLAGS,
    "broken+years": BROKEN_FLAGS + YEAR_FLAGS,
}


def select_training(meta, policy):
    t = meta[meta.split == "train"]
    flags = POLICIES[policy]
    keep = [not has_flag(f, flags) for f in t["flags"]]
    return t[keep]


def val_scoring_cases(meta):
    v = meta[meta.split == "val"]
    keep = [not has_flag(f, BROKEN_FLAGS) for f in v["flags"]]
    return v[keep]


# ----------------------------------------------------------------------
# Smooth extension of a water-surface field
# ----------------------------------------------------------------------

def extend_field(values, known, sigma=6.0):
    """Fill unknown pixels with the nearest known value, then smooth only the
    filled part. A water-surface difference is smooth, so this is a
    physically reasonable lateral extension."""
    if known.all():
        return values.astype(np.float32)
    idx = ndi.distance_transform_edt(~known, return_distances=False,
                                     return_indices=True)
    filled = values[idx[0], idx[1]].astype(np.float32)
    smooth = ndi.gaussian_filter(filled, sigma)
    return np.where(known, values, smooth).astype(np.float32)


# ----------------------------------------------------------------------
# Stage A: pseudo-terrain + discharge interpolation (training data only)
# ----------------------------------------------------------------------

def build_stage_a_features(meta, out_dir=FEATURE_DIR, force=False):
    """Load all training rasters once, build crop, pseudo-terrain T,
    domain E (training flood envelope) and the H stack of every training
    case. Cached to dataset/processed/pg_features/."""
    out_dir = Path(out_dir)
    cache = out_dir / "stage_a_features.npz"
    if cache.exists() and not force:
        log(f"Using cached Stage-A features: {cache}")
        return load_stage_a_features(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = meta[meta.split == "train"].copy()
    # Terrain cases: everything except physically broken rasters.
    log(f"Loading {len(train)} training rasters ...")
    full = {}
    union = None
    geo0 = None
    for i, r in enumerate(train.itertuples(), 1):
        d, v, geo = read_raster(r.tif)
        if geo0 is None:
            geo0 = geo
        elif d.shape != geo0["shape"]:
            raise ValueError(f"Shape mismatch Year{r.year} Plan{r.plan}")
        full[(r.year, r.plan)] = (d.astype(np.float16), v)
        union = v.copy() if union is None else (union | v)
        if i % 10 == 0:
            log(f"  loaded {i}/{len(train)}")
    h, w = geo0["shape"]
    rows = np.where(union.any(1))[0]
    cols = np.where(union.any(0))[0]
    r0 = max(0, rows[0] - CROP_PAD)
    r1 = min(h, rows[-1] + 1 + CROP_PAD)
    c0 = max(0, cols[0] - CROP_PAD)
    c1 = min(w, cols[-1] + 1 + CROP_PAD)
    # make the crop at least one patch in each direction
    if r1 - r0 < PATCH:
        r0 = max(0, min(r0, h - PATCH)); r1 = r0 + PATCH
    if c1 - c0 < PATCH:
        c0 = max(0, min(c0, w - PATCH)); c1 = c0 + PATCH
    crop = (int(r0), int(r1), int(c0), int(c1))
    log(f"Crop rows {r0}:{r1}, cols {c0}:{c1} "
        f"({r1 - r0} x {c1 - c0} of {h} x {w})")

    cases = {}
    for key, (d, v) in full.items():
        cases[key] = (d[r0:r1, c0:c1].astype(np.float32), v[r0:r1, c0:c1])
    del full

    # ---- pseudo-terrain T = z - WSE_ref ---------------------------------
    terrain_keys = [k for k in cases
                    if not has_flag(train.set_index(["year", "plan"])
                                    .loc[k, "flags"], ["nonmonotonic_extent"])]
    terrain_keys.sort(key=lambda k: -int(cases[k][1].sum()))
    ref = terrain_keys[0]
    d_ref, v_ref = cases[ref]
    T = np.full(d_ref.shape, np.nan, np.float32)
    T[v_ref] = -d_ref[v_ref]
    known = v_ref.copy()
    log(f"Reference case Year{ref[0]} Plan{ref[1]} "
        f"({int(v_ref.sum()):,} wet pixels)")
    for k in terrain_keys[1:]:
        d, v = cases[k]
        new = v & ~known
        if not new.any():
            continue
        ov = v & known
        if ov.sum() < 100:
            continue
        H = np.where(ov, d + np.nan_to_num(T), 0.0).astype(np.float32)
        H_ext = extend_field(H, ov)
        T[new] = H_ext[new] - d[new]
        known |= new
    E = known
    log(f"Training flood envelope E: {int(E.sum()):,} pixels")

    # ---- H stack ---------------------------------------------------------
    keys = sorted(cases)
    T0 = np.nan_to_num(T, nan=0.0)
    Hs = np.zeros((len(keys), int(E.sum())), np.float32)
    for i, k in enumerate(keys):
        d, v = cases[k]
        v = v & E
        H = np.where(v, d + T0, 0.0).astype(np.float32)
        H_ext = extend_field(H, v)
        dry = E & ~v
        H_ext[dry] = np.minimum(H_ext[dry], T0[dry] - DRY_EPS)
        Hs[i] = H_ext[E]
    np.savez(
        cache, T=T, E=E, H=Hs,
        keys=np.array(keys, dtype=np.int32),
        crop=np.array(crop), shape=np.array([h, w]),
        ref=np.array(ref),
    )
    log(f"Saved {cache} ({cache.stat().st_size / 1e6:.0f} MB)")
    return load_stage_a_features(out_dir)


def load_stage_a_features(out_dir=FEATURE_DIR):
    z = np.load(Path(out_dir) / "stage_a_features.npz")
    feat = {k: z[k] for k in z.files}
    feat["keys"] = [tuple(int(a) for a in k) for k in feat["keys"]]
    feat["crop"] = tuple(int(a) for a in feat["crop"])
    feat["shape"] = tuple(int(a) for a in feat["shape"])
    cfg_file = Path(out_dir) / "stage_a_config.json"
    feat["config"] = json.loads(cfg_file.read_text()) if cfg_file.exists() \
        else None
    return feat


def stage_a_signed(feat, meta, target_row, cfg, exclude_years=()):
    """Signed Stage-A depth (m) on the envelope pixels E (1-D array).

    cfg = {"policy", "bw_q", "bw_v", "ridge"}: local-linear kernel regression
    of H_k in log(peak Q), optional kernel in log(volume)."""
    m = meta.set_index(["year", "plan"])
    allowed = set(map(tuple, select_training(meta, cfg["policy"])
                      [["year", "plan"]].values.tolist()))
    rows = [i for i, k in enumerate(feat["keys"])
            if k in allowed and k[0] not in exclude_years]
    if len(rows) < 2:
        raise ValueError("Too few training cases for Stage A")
    keys = [feat["keys"][i] for i in rows]
    xk = np.array([m.loc[k, "log_peak"] for k in keys])
    vk = np.array([m.loc[k, "log_volume"] for k in keys])
    xq = float(target_row["log_peak"])
    vq = float(target_row["log_volume"])
    u = xk - xq
    # adaptive bandwidth: never fewer than ~3 discharges inside one bandwidth
    k_nn = min(3, len(u))
    bw = max(cfg["bw_q"], float(np.sort(np.abs(u))[k_nn - 1]))
    w = np.exp(-0.5 * (u / bw) ** 2)
    if cfg.get("bw_v"):
        w *= np.exp(-0.5 * ((vk - vq) / cfg["bw_v"]) ** 2)
    if w.max() < 1e-12:            # far from all cases: nearest in log Q
        w = (np.abs(u) == np.abs(u).min()).astype(float)
    w = w / w.max()
    S0, S1, S2 = w.sum(), (w * u).sum(), (w * u * u).sum()
    lam = cfg.get("ridge", 0.0) * S0 * bw ** 2
    den = S0 * (S2 + lam) - S1 ** 2
    H = feat["H"][rows]
    T0 = (w.astype(np.float32) @ H)
    if den <= 1e-9 * max(S0 * S2, 1e-12):      # degenerate: local constant
        Hq = T0 / S0
    else:
        T1 = ((w * u).astype(np.float32) @ H)
        Hq = ((S2 + lam) * T0 - S1 * T1) / den
    T = np.nan_to_num(feat["T"][feat["E"]], nan=0.0)
    return (Hq - T).astype(np.float32)


def envelope_to_crop(feat, values, fill):
    out = np.full(feat["E"].shape, fill, np.float32)
    out[feat["E"]] = values
    return out


def crop_to_full(feat, crop_values, fill):
    r0, r1, c0, c1 = feat["crop"]
    out = np.full(feat["shape"], fill, np.float32)
    out[r0:r1, c0:c1] = crop_values
    return out


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def accumulate(acc, pred, actual, valid, wet_thr):
    """Accumulate both evaluation protocols for one case (full rasters).

    A (old protocol): pixels where HEC-RAS is valid (ground-truth mask).
    B (independent extent): pixels wet in HEC-RAS OR predicted wet; dry
      pixels count as 0 m. No ground-truth information is used to make
      the prediction in either case - the GT mask only selects the pixels
      that are scored in protocol A.
    """
    pw = pred > wet_thr
    e_a = pred[valid] - actual[valid]
    union = valid | pw
    e_b = np.where(pw, pred, 0.0)[union] - np.where(valid, actual, 0.0)[union]
    tp = int((pw & valid).sum()); fp = int((pw & ~valid).sum())
    fn = int((~pw & valid).sum())
    res = {
        "valid_pixels": int(valid.sum()),
        "MAE_m": float(np.abs(e_a).mean()),
        "RMSE_m": float(np.sqrt((e_a ** 2).mean())),
        "union_pixels": int(union.sum()),
        "MAE_union_m": float(np.abs(e_b).mean()),
        "RMSE_union_m": float(np.sqrt((e_b ** 2).mean())),
        "extent_precision": tp / max(tp + fp, 1),
        "extent_recall": tp / max(tp + fn, 1),
        "extent_CSI": tp / max(tp + fp + fn, 1),
        "pred_wet_pixels": int(pw.sum()),
    }
    for k, v in (("a_abs", np.abs(e_a).sum()), ("a_sq", (e_a ** 2).sum()),
                 ("a_n", e_a.size), ("b_abs", np.abs(e_b).sum()),
                 ("b_sq", (e_b ** 2).sum()), ("b_n", e_b.size),
                 ("tp", tp), ("fp", fp), ("fn", fn)):
        acc[k] = acc.get(k, 0.0) + float(v)
    for (lo, hi), lab in zip(DEPTH_BINS, BIN_LABELS):
        b = valid & (actual >= lo) & (actual < hi)
        e = pred[b] - actual[b]
        acc.setdefault(lab, [0.0, 0.0, 0.0, 0.0])
        acc[lab][0] += float(np.abs(e).sum())
        acc[lab][1] += float((e ** 2).sum())
        acc[lab][2] += float(e.size)
        acc[lab][3] += float(e.sum())
    fa = pw & ~valid
    acc.setdefault("false_wet", [0.0, 0.0, 0.0, 0.0])
    acc["false_wet"][0] += float(pred[fa].sum())
    acc["false_wet"][1] += float((pred[fa] ** 2).sum())
    acc["false_wet"][2] += float(fa.sum())
    acc["false_wet"][3] += float(pred[fa].sum())
    return res


def summarize(acc):
    out = {
        "valid_pixels": int(acc["a_n"]),
        "MAE_m": acc["a_abs"] / acc["a_n"],
        "RMSE_m": math.sqrt(acc["a_sq"] / acc["a_n"]),
        "union_pixels": int(acc["b_n"]),
        "MAE_union_m": acc["b_abs"] / acc["b_n"],
        "RMSE_union_m": math.sqrt(acc["b_sq"] / acc["b_n"]),
        "extent_precision": acc["tp"] / max(acc["tp"] + acc["fp"], 1),
        "extent_recall": acc["tp"] / max(acc["tp"] + acc["fn"], 1),
        "extent_CSI": acc["tp"] / max(acc["tp"] + acc["fp"] + acc["fn"], 1),
    }
    bins = []
    for lab in BIN_LABELS + ["false_wet"]:
        a, s, n, b = acc.get(lab, [0, 0, 0, 0])
        bins.append({
            "depth_range": lab if lab != "false_wet"
            else "HEC-RAS dry, predicted wet",
            "pixels": int(n),
            "MAE_m": a / n if n else float("nan"),
            "RMSE_m": math.sqrt(s / n) if n else float("nan"),
            "mean_error_m": b / n if n else float("nan"),
        })
    return out, bins


# ----------------------------------------------------------------------
# Stage-A configuration selection on validation (Year 5)
# ----------------------------------------------------------------------

def select_stage_a_config(feat, meta, out_dir=FEATURE_DIR):
    r0, r1, c0, c1 = feat["crop"]
    val = val_scoring_cases(meta)
    log(f"Selecting Stage-A configuration on {len(val)} validation cases")
    loaded = []
    for r in val.itertuples():
        d, v, _ = read_raster(r.tif)
        outside = int((v & ~crop_to_full(feat, feat["E"].astype(np.float32),
                                         0).astype(bool)).sum())
        loaded.append((r, d, v, outside))
    grid = []
    for policy in POLICIES:
        if len(select_training(meta, policy)) < 2:
            continue
        for bw_q in (0.08, 0.15, 0.25, 0.4):
            for bw_v in (None, 0.5):
                for ridge in (0.0, 0.05):
                    grid.append({"policy": policy, "bw_q": bw_q,
                                 "bw_v": bw_v, "ridge": ridge})
    results = []
    for cfg in grid:
        accs = {thr: {} for thr in (0.001, 0.05, 0.1)}
        for r, d, v, _ in loaded:
            s = stage_a_signed(feat, meta, r._asdict(), cfg)
            pred = crop_to_full(feat, envelope_to_crop(
                feat, np.maximum(s, 0.0), 0.0), 0.0)
            for thr, acc in accs.items():
                p = np.where(pred > thr, pred, 0.0)
                accumulate(acc, p, d, v, thr)
        for thr, acc in accs.items():
            s_, _ = summarize(acc)
            results.append({**cfg, "wet_threshold": thr, **s_})
    df = pd.DataFrame(results).sort_values("MAE_union_m")
    df.to_csv(Path(out_dir) / "stage_a_validation_grid.csv", index=False)
    best = df.iloc[0].to_dict()
    cfg = {"policy": best["policy"], "bw_q": float(best["bw_q"]),
           "bw_v": None if pd.isna(best["bw_v"]) else float(best["bw_v"]),
           "ridge": float(best["ridge"]), "wet_threshold": float(best["wet_threshold"]),
           "val_MAE_m": best["MAE_m"], "val_RMSE_m": best["RMSE_m"],
           "val_MAE_union_m": best["MAE_union_m"],
           "val_RMSE_union_m": best["RMSE_union_m"],
           "val_extent_CSI": best["extent_CSI"]}
    (Path(out_dir) / "stage_a_config.json").write_text(
        json.dumps(cfg, indent=2))
    cols = ["policy", "bw_q", "bw_v", "ridge", "wet_threshold", "MAE_m",
            "RMSE_m",
            "MAE_union_m", "RMSE_union_m", "extent_CSI"]
    print(df[cols].head(10).to_string(index=False))
    log(f"Selected Stage-A config: {cfg}")
    for r, d, v, outside in loaded:
        if outside:
            log(f"  Year{r.year} Plan{r.plan}: {outside:,} HEC-RAS wet pixels "
                "lie outside the training flood envelope (unpredictable)")
    return cfg


# ----------------------------------------------------------------------
# Neural-network part (imported lazily so the Stage-A code needs no torch)
# ----------------------------------------------------------------------

SCALAR_NAMES = ["log_peak", "log_volume", "dur50_h"]
N_INPUT = 5      # signed stage-A, pseudo-terrain, envelope flag, x, y


def scalar_stats(meta, policy, names=SCALAR_NAMES):
    t = select_training(meta, policy)
    return {n: (float(t[n].mean()), float(t[n].std() + 1e-6))
            for n in names}


def scalar_vector(row, stats):
    # order = insertion order of stats (saved in the checkpoint)
    return np.array([(float(row[n]) - m) / s for n, (m, s) in stats.items()],
                    np.float32)


def static_channels(feat, depth_scale):
    """Static input channels on the crop: pseudo-terrain, envelope, x, y."""
    r0, r1, c0, c1 = feat["crop"]
    E = feat["E"]
    T = np.where(E, np.nan_to_num(feat["T"]) / depth_scale, SIGNED_CLIP)
    T = np.clip(T, -SIGNED_CLIP, SIGNED_CLIP).astype(np.float32)
    x, y = norm_xy(feat["shape"])
    xs = np.broadcast_to(x[None, c0:c1], E.shape).astype(np.float32)
    ys = np.broadcast_to(y[r0:r1, None], E.shape).astype(np.float32)
    return np.stack([T, E.astype(np.float32), xs, ys])


def signed_channel(feat, signed_env, depth_scale):
    s = envelope_to_crop(feat, signed_env / depth_scale, -SIGNED_CLIP)
    return np.clip(s, -SIGNED_CLIP, SIGNED_CLIP).astype(np.float32)


FEATURE_SETS = {
    # full : signed Stage A, pseudo-terrain, envelope, x, y + 3 hydrograph
    #        scalars. With only 5 consistent training hydrographs the
    #        scalars and x/y let the network memorise year-specific
    #        corrections (observed: validation got worse from epoch 1).
    # local: signed Stage A, pseudo-terrain, envelope + log peak Q only.
    #        The network can only learn corrections that depend on local
    #        terrain / water-surface geometry, which transfer across years.
    "full": {"channels": 5, "scalars": ["log_peak", "log_volume", "dur50_h"]},
    "local": {"channels": 3, "scalars": ["log_peak"]},
}


def build_model(name, n_scalar=len(SCALAR_NAMES), n_input=N_INPUT):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def zero_last(head):
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)

    if name == "unet":
        # Same U-Net blocks / depth / width as train_unet_improved.py;
        # only the input channels and the output head differ.
        from train_unet_improved import Block, BASE

        class PGUNet(nn.Module):
            def __init__(self):
                super().__init__()
                B = BASE
                self.pool = nn.MaxPool2d(2)
                self.e1 = Block(n_input, B)
                self.e2 = Block(B, B * 2)
                self.e3 = Block(B * 2, B * 4)
                self.e4 = Block(B * 4, B * 8)
                self.mid = Block(B * 8, B * 16)
                self.d4 = Block(B * 24, B * 8)
                self.d3 = Block(B * 12, B * 4)
                self.d2 = Block(B * 6, B * 2)
                self.d1 = Block(B * 3, B)
                self.head = nn.Sequential(
                    nn.Conv2d(B + n_scalar, 32, 1), nn.ReLU(inplace=True),
                    nn.Conv2d(32, 1, 1))
                zero_last(self.head)

            def up(self, x, skip):
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                  align_corners=False)
                return torch.cat([x, skip], 1)

            def forward(self, x, s):
                a = self.e1(x)
                b = self.e2(self.pool(a))
                c = self.e3(self.pool(b))
                d = self.e4(self.pool(c))
                z = self.mid(self.pool(d))
                z = self.d4(self.up(z, d))
                z = self.d3(self.up(z, c))
                z = self.d2(self.up(z, b))
                z = self.d1(self.up(z, a))
                smap = s[:, :, None, None].expand(-1, -1, *z.shape[-2:])
                return x[:, :1] + self.head(torch.cat([z, smap], 1))

        return PGUNet()

    if name == "deeplab":
        from torchvision.models.segmentation import \
            deeplabv3_mobilenet_v3_large

        def groups_for(c):
            for g in (8, 4, 2, 1):
                if c % g == 0:
                    return g

        def bn_to_gn(module):
            # BatchNorm with batch size 1 standardises each patch on its own
            # and erases every spatially-constant input (discharge, absolute
            # position): the cause of the DeepLab collapse. GroupNorm behaves
            # identically in train and eval mode, independent of batch size.
            for n, ch in module.named_children():
                if isinstance(ch, nn.BatchNorm2d):
                    setattr(module, n, nn.GroupNorm(
                        groups_for(ch.num_features), ch.num_features))
                else:
                    bn_to_gn(ch)

        class PGDeepLab(nn.Module):
            def __init__(self):
                super().__init__()
                m = deeplabv3_mobilenet_v3_large(
                    weights=None, weights_backbone=None, num_classes=1,
                    aux_loss=False)
                old = m.backbone["0"][0]
                m.backbone["0"][0] = nn.Conv2d(
                    n_input, old.out_channels, old.kernel_size, old.stride,
                    old.padding, bias=False)
                m.classifier[-1] = nn.Conv2d(256, 32, 1)
                bn_to_gn(m)
                self.m = m
                self.head = nn.Sequential(
                    nn.Conv2d(32 + n_scalar, 32, 1), nn.ReLU(inplace=True),
                    nn.Conv2d(32, 1, 1))
                zero_last(self.head)

            def forward(self, x, s):
                f = self.m(x)["out"]          # upsampled to input size
                smap = s[:, :, None, None].expand(-1, -1, *f.shape[-2:])
                return x[:, :1] + self.head(torch.cat([f, smap], 1))

        return PGDeepLab()

    raise ValueError(name)


def tile_starts(length, patch=PATCH, stride=192):
    if length <= patch:
        return [0]
    s = list(range(0, length - patch + 1, stride))
    if s[-1] != length - patch:
        s.append(length - patch)
    return s


def sliding_predict(model, inputs, scalars, device, stride=192, batch=8):
    """Signed normalised output on the crop, Hann-weighted blending of
    overlapping tiles (avoids seams)."""
    import torch
    _, h, w = inputs.shape
    win = np.hanning(PATCH + 2)[1:-1].astype(np.float32)
    win2 = np.outer(win, win) + 1e-3
    acc = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    pos = [(t, l) for t in tile_starts(h, stride=stride)
           for l in tile_starts(w, stride=stride)]
    s = torch.from_numpy(scalars[None]).to(device)
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(pos), batch):
            chunk = pos[i:i + batch]
            xb = np.stack([inputs[:, t:t + PATCH, l:l + PATCH]
                           for t, l in chunk])
            out = model(torch.from_numpy(xb).to(device),
                        s.expand(len(chunk), -1)).float().cpu().numpy()[:, 0]
            for (t, l), o in zip(chunk, out):
                acc[t:t + PATCH, l:l + PATCH] += o * win2
                wsum[t:t + PATCH, l:l + PATCH] += win2
    return acc / np.maximum(wsum, 1e-6)


def pick_device(name):
    import torch
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


# ----------------------------------------------------------------------
# CLI: build Stage-A features and select the configuration on validation
# ----------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="rebuild cached features")
    args = ap.parse_args()
    meta = load_case_table()
    feat = build_stage_a_features(meta, force=args.force)
    select_stage_a_config(feat, meta)
