"""
audit_dataset.py - independent verification of all HEC-RAS depth rasters and
of the existing model predictions. Read-only: it writes only

    metadata/case_audit.csv               one row per case, with flags
    metadata/prediction_alignment_audit.csv   (old prediction rasters)

Checks per case
  * raster size, transform, CRS, NoData value, valid / total pixel counts
  * TIF vs TXT equality (optional, --check-txt; slow)
  * duplicate rasters (identical depth arrays)
  * same terrain: depth difference to the largest-extent case must be
    smooth (terrain cancels); also wet-mask nesting
  * physical consistency of flood extent with peak discharge

Flags written to case_audit.csv (';'-separated):
  nonmonotonic_extent          extent < 70 % of a LOWER-discharge plan of the
                               same year (physically impossible for one
                               terrain -> incomplete / failed simulation)
  duplicate_raster_different_q identical raster as another plan whose peak
                               discharge differs (label mismatch)
  duplicate_raster_same_q      identical raster, identical discharge (harmless)
  year_discharge_inconsistent  whole year's extents disagree with its
                               discharges by > 1.5x (|mean log residual| > 0.4)
  terrain_inconsistent         depth difference to the reference is not smooth
Flags never change model inputs; they decide which training cases are used
(selected on validation) and which test cases are reported separately.
"""

from pathlib import Path
import argparse
import hashlib

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import pg_common as pg


def roughness(field, mask):
    f = np.where(mask, field, 0.0).astype(np.float64)
    inner = ndi.uniform_filter(mask.astype(np.float32), 3) > 0.999
    if inner.sum() < 100:
        return float("nan")
    return float(np.median(np.abs(f - ndi.uniform_filter(f, 3))[inner]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-txt", action="store_true",
                    help="also compare every TIF with its ASCII TXT")
    args = ap.parse_args()

    meta = pd.read_csv(pg.METADATA_FILE)
    split = {}
    for name in ("train", "val", "test"):
        s = pd.read_csv(pg.SPLITS_DIR / f"{name}.csv")
        for y, p in zip(s.year, s.plan):
            split[(int(y), int(p))] = name
    rows = []
    masks = {}
    hashes = {}
    geo_ref = None
    print("Pass 1: reading all rasters ...")
    for r in meta.itertuples():
        path = pg.resolve_path(r.dem_path)
        d, v, geo = pg.read_raster(path)
        if geo_ref is None:
            geo_ref = geo
        hf = pg.hydrograph_features(int(r.year), int(r.plan))
        row = {
            "year": int(r.year), "plan": int(r.plan),
            "split": split.get((int(r.year), int(r.plan)), "unused"),
            "peak_q": hf["peak"], "volume_log": hf["log_volume"],
            "rows": d.shape[0], "cols": d.shape[1],
            "total_pixels": d.size, "valid_pixels": int(v.sum()),
            "depth_min": float(d[v].min()), "depth_max": float(d[v].max()),
            "depth_mean": float(d[v].mean()),
            "same_shape": d.shape == geo_ref["shape"],
            "same_transform": (geo["transform"] == geo_ref["transform"]),
            "crs": str(geo["crs"]), "nodata": geo["nodata"],
        }
        if args.check_txt:
            txt = pg.resolve_path(r.depth_path)
            dt, vt, _ = pg.read_raster(txt)
            row["txt_mask_equal"] = bool((vt == v).all())
            row["txt_max_abs_diff"] = float(np.abs(dt - d)[v].max())
        h = hashlib.sha1(np.where(v, d, -1).tobytes()).hexdigest()
        hashes[(row["year"], row["plan"])] = h
        masks[(row["year"], row["plan"])] = np.packbits(v)
        rows.append(row)
        print(f"  Year{r.year} Plan{r.plan}: valid {row['valid_pixels']:,} "
              f"/ {row['total_pixels']:,}  max {row['depth_max']:.2f} m")
    df = pd.DataFrame(rows)
    shape = geo_ref["shape"]
    flags = {k: [] for k in zip(df.year, df.plan)}

    # duplicates
    by_hash = {}
    for k, h in hashes.items():
        by_hash.setdefault(h, []).append(k)
    q = dict(zip(zip(df.year, df.plan), df.peak_q))
    for group in by_hash.values():
        if len(group) > 1:
            same_q = len({round(q[k], 2) for k in group}) == 1
            for k in group:
                flags[k].append("duplicate_raster_same_q" if same_q
                                else "duplicate_raster_different_q")
                others = [f"Y{a}P{b}" for a, b in group if (a, b) != k]
                print(f"  duplicate: Year{k[0]} Plan{k[1]} == {others} "
                      f"(peak Q {[q[g] for g in group]})")

    # within-year monotonicity of extent
    for y, g in df.groupby("year"):
        g = g.sort_values("peak_q")
        best = 0
        for rr in g.itertuples():
            if rr.valid_pixels < 0.7 * best:
                flags[(rr.year, rr.plan)].append("nonmonotonic_extent")
            best = max(best, rr.valid_pixels)

    # year-level consistency of extent vs discharge (robust linear fit)
    ok = np.array([not any(f.startswith(("nonmono", "duplicate_raster_diff"))
                           for f in flags[k]) for k in zip(df.year, df.plan)])
    x = np.log(df.peak_q.values); yv = np.log(df.valid_pixels.values)
    coef = np.polyfit(x[ok], yv[ok], 1)
    for _ in range(5):                      # iteratively reweighted fit
        res = yv - np.polyval(coef, x)
        s = 1.4826 * np.median(np.abs(res[ok])) + 1e-9
        wts = np.clip(1 - (res / (4.685 * s)) ** 2, 0, None) ** 2 * ok
        coef = np.polyfit(x, yv, 1, w=np.sqrt(wts + 1e-12))
    df["extent_log_residual"] = yv - np.polyval(coef, x)
    year_res = df[ok].groupby("year").extent_log_residual.mean()
    for y, rr in year_res.items():
        if abs(rr) > 0.4:
            for k in flags:
                if k[0] == y:
                    flags[k].append("year_discharge_inconsistent")
    print("\nMean log-extent residual per year (0 = consistent):")
    print(year_res.round(3).to_string())

    # same terrain check against the largest valid case
    ref_key = max((k for k in flags if not flags[k]),
                  key=lambda k: df.set_index(["year", "plan"])
                  .loc[k, "valid_pixels"])
    ref_row = df.set_index(["year", "plan"]).loc[ref_key]
    d_ref, v_ref, _ = pg.read_raster(pg.resolve_path(
        meta.set_index(["year", "plan"]).loc[ref_key, "dem_path"]))
    print(f"\nPass 2: terrain consistency against Year{ref_key[0]} "
          f"Plan{ref_key[1]} ...")
    nest, rough_d, rough_diff = [], [], []
    union = np.zeros(shape, bool)
    for r in meta.itertuples():
        k = (int(r.year), int(r.plan))
        d, v, _ = pg.read_raster(pg.resolve_path(r.dem_path))
        union |= v
        both = v & v_ref
        nest.append(float((v & v_ref).sum() / max(v.sum(), 1)))
        rd = roughness(d, both); rdf = roughness(d - d_ref, both)
        rough_d.append(rd); rough_diff.append(rdf)
        if rd > 0 and rdf > 0.2 * rd:
            flags[k].append("terrain_inconsistent")
    df["fraction_wet_inside_reference"] = nest
    df["roughness_depth"] = rough_d
    df["roughness_depth_minus_reference"] = rough_diff
    df["flags"] = [";".join(flags[k]) for k in zip(df.year, df.plan)]
    df.to_csv(pg.AUDIT_FILE, index=False)

    print("\n================ SUMMARY ================")
    print(f"Cases: {len(df)}  | raster {shape[0]} x {shape[1]} = "
          f"{shape[0] * shape[1]:,} pixels")
    print("All same shape:", bool(df.same_shape.all()),
          "| all same transform:", bool(df.same_transform.all()),
          "| CRS:", sorted(df.crs.unique()))
    print(f"Union of all flood extents: {int(union.sum()):,} pixels")
    print(f"Median roughness ratio (diff/depth): "
          f"{np.nanmedian(np.array(rough_diff) / np.array(rough_d)):.4f} "
          "(0 = identical terrain)")
    if args.check_txt:
        print("TIF == TXT for all cases:",
              bool(df.txt_mask_equal.all() and
                   (df.txt_max_abs_diff < 1e-4).all()))
    print("\nFlagged cases:")
    print(df[df["flags"] != ""][["year", "plan", "split", "peak_q",
                             "valid_pixels", "depth_max", "flags"]]
          .to_string(index=False))
    print(f"\nSaved {pg.AUDIT_FILE}")

    # ---------------- existing prediction rasters -------------------------
    old = {
        "DeepLabV3_original": "outputs/full_raster_evaluation",
        "DeepLabV3_improved": "outputs/full_raster_evaluation_improved",
        "UNet_original": "outputs/unet/full_raster_evaluation",
        "UNet_v2": "outputs/unet/full_raster_evaluation_v2",
    }
    rows = []
    test = df[df.split == "test"]
    for name, rel in old.items():
        pdir = pg.PROJECT / rel / "predicted_tif"
        per_case = pg.PROJECT / rel / "per_case_metrics.csv"
        logged = pd.read_csv(per_case) if per_case.exists() else None
        for r in test.itertuples():
            f = pdir / f"Year{r.year}_Plan{r.plan}_predicted.tif"
            if not f.exists():
                continue
            gt_path = pg.resolve_path(meta.set_index(["year", "plan"])
                                      .loc[(r.year, r.plan), "dem_path"])
            d, v, g = pg.read_raster(gt_path)
            p, pv, pg_geo = pg.read_raster(f)
            same_grid = (p.shape == d.shape and
                         pg_geo["transform"] == g["transform"])
            e = p[v] - d[v]
            out = {"model": name, "year": r.year, "plan": r.plan,
                   "file_is_geotiff": open(f, "rb").read(2) in (b"II", b"MM"),
                   "same_grid": same_grid,
                   "nodata_mask_equals_hecras_mask": bool((pv == v).all()),
                   "valid_pixels": int(v.sum()),
                   "MAE_recomputed_m": float(np.abs(e).mean()),
                   "RMSE_recomputed_m": float(np.sqrt((e ** 2).mean()))}
            if logged is not None:
                lr = logged[(logged.year == r.year) & (logged.plan == r.plan)]
                if len(lr):
                    out["MAE_logged_m"] = float(lr.MAE_m.iloc[0])
            rows.append(out)
    if rows:
        a = pd.DataFrame(rows)
        a.to_csv(pg.PROJECT / "metadata" / "prediction_alignment_audit.csv",
                 index=False)
        print("\nExisting prediction rasters (test cases):")
        print(a.groupby("model")[["same_grid",
                                  "nodata_mask_equals_hecras_mask",
                                  "file_is_geotiff"]].all().to_string())
        if "MAE_logged_m" in a:
            print("max |recomputed - logged MAE| per model:")
            print((a.MAE_recomputed_m - a.MAE_logged_m).abs()
                  .groupby(a.model).max().to_string())


if __name__ == "__main__":
    main()
