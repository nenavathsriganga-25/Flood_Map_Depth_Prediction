"""
evaluate_pg.py - full-raster evaluation on the 20 independent test cases.

    python evaluate_pg.py --model baseline     # Stage A only (no network)
    python evaluate_pg.py --model unet
    python evaluate_pg.py --model deeplab
    python evaluate_pg.py --compare            # table of all models

The prediction NEVER uses the HEC-RAS mask or depth of the test case.
Two scoring protocols are reported:
  A  'GT-valid'  : pixels where HEC-RAS has a depth (same as the old
                   evaluators, so numbers are directly comparable)
  B  'union'     : pixels wet in HEC-RAS OR in the prediction, dry = 0 m
                   (penalises missed AND false flooding = independent extent)
Each is reported for all 20 test cases and for the 18 cases that pass the
physical-consistency audit (Year1 Plan9/10 are flagged: highest discharges
but ~64k wet pixels and 3.6 m maximum depth).

Outputs in outputs/pg/<model>/: predicted_tif/ (real GeoTIFFs, NoData where
predicted dry), comparison_images/, per_case_metrics.csv,
overall_metrics.csv, depth_range_metrics.csv, selected_pixels.csv
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

import pg_common as pg

OLD = {
    "DeepLabV3_original": "outputs/full_raster_evaluation/predicted_tif",
    "DeepLabV3_improved": "outputs/full_raster_evaluation_improved/predicted_tif",
    "UNet_original": "outputs/unet/full_raster_evaluation/predicted_tif",
    "UNet_v2": "outputs/unet/full_raster_evaluation_v2/predicted_tif",
}
CLASS_EDGES = [0.001, 0.25, 0.5, 1.0, 2.0, 3.0, 100.0]
CLASS_COLORS = ["#e5f5e0", "#2ca02c", "#98df8a", "#00ffff", "#1f4fff",
                "#08306b"]


def predict_case(model_name, row, meta, feat, cfg, net=None):
    s_env = pg.stage_a_signed(feat, meta, row, cfg)
    E = feat["E"]
    if model_name == "baseline":
        dep = np.where(E, np.maximum(pg.envelope_to_crop(feat, s_env, 0), 0),
                       0.0)
        thr = cfg["wet_threshold"]
    else:
        model, ck, device = net
        sc = ck["depth_scale"]
        n_ch = ck.get("n_input", pg.N_INPUT)
        x = np.concatenate([pg.signed_channel(feat, s_env, sc)[None],
                            pg.static_channels(feat, sc)[:n_ch - 1]])
        z = pg.sliding_predict(model, x, pg.scalar_vector(
            row, ck["scalar_stats"]), device, stride=192)
        dep = np.where(E, np.maximum(z * sc, 0.0), 0.0)
        thr = ck["wet_threshold"]
    full = pg.crop_to_full(feat, dep, 0.0)
    return np.where(full > thr, full, 0.0).astype(np.float32), thr


def comparison_png(path, actual, valid, pred, thr, crop, title):
    r0, r1, c0, c1 = crop
    a = np.ma.masked_where(~valid, actual)[r0:r1, c0:c1]
    pw = pred > thr
    p = np.ma.masked_where(~pw, pred)[r0:r1, c0:c1]
    union = (valid | pw)[r0:r1, c0:c1]
    err = np.ma.masked_where(~union, (pred - np.where(valid, actual, 0))
                             [r0:r1, c0:c1])
    agree = np.zeros(a.shape, np.int8)
    v, q = valid[r0:r1, c0:c1], pw[r0:r1, c0:c1]
    agree[v & q] = 1; agree[~v & q] = 2; agree[v & ~q] = 3
    cmap = ListedColormap(CLASS_COLORS); norm = BoundaryNorm(CLASS_EDGES, 6)
    fig, ax = plt.subplots(2, 2, figsize=(16, 9))
    for axx, data, t in ((ax[0, 0], a, "HEC-RAS depth (m)"),
                         (ax[0, 1], p, "Predicted depth (m)")):
        im = axx.imshow(data, cmap=cmap, norm=norm, interpolation="nearest")
        axx.set_title(t)
        fig.colorbar(im, ax=axx, ticks=CLASS_EDGES[:-1], fraction=0.03)
    lim = 1.0
    im = ax[1, 0].imshow(err, cmap="RdBu_r", vmin=-lim, vmax=lim,
                         interpolation="nearest")
    ax[1, 0].set_title("Error = predicted - HEC-RAS (m), dry = 0")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.03)
    ac = ListedColormap(["white", "#4a90d9", "#d62728", "#ff9f1c"])
    ax[1, 1].imshow(agree, cmap=ac, vmin=0, vmax=3, interpolation="nearest")
    ax[1, 1].set_title("Extent: blue = both wet, red = false wet, "
                       "orange = missed")
    for axx in ax.ravel():
        axx.set_axis_off()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pixel_selection(actual, valid):
    pos = np.argwhere(valid)                          # same order as notebook
    pick = [tuple(p) for p in pos[np.linspace(0, len(pos) - 1, 10,
                                              dtype=int)]]
    tags = ["notebook_10"] * 10
    for (lo, hi), lab in zip(pg.DEPTH_BINS, pg.BIN_LABELS):
        b = np.argwhere(valid & (actual >= lo) & (actual < hi))
        if len(b):
            for p in b[np.linspace(0, len(b) - 1, 2, dtype=int)]:
                pick.append(tuple(p)); tags.append(f"bin_{lab}")
    dmax = np.unravel_index(np.argmax(np.where(valid, actual, -1)),
                            actual.shape)
    pick.append(tuple(dmax)); tags.append("deepest_pixel")
    return pick, tags


def evaluate(model_name, compare_old, tag=""):
    meta = pg.load_case_table()
    feat = pg.load_stage_a_features()
    cfg = feat["config"]
    if cfg is None:
        raise RuntimeError("Run python pg_common.py first")
    net = None
    if model_name != "baseline":
        import torch
        device = pg.pick_device("auto")
        ck = torch.load(pg.PG_OUT / (model_name + tag) / "models" /
                        f"pg_{model_name}_best.pth", map_location=device,
                        weights_only=False)
        cfg = ck["stage_a_config"]
        model = pg.build_model(model_name,
                               n_scalar=len(ck.get("scalars",
                                                   pg.SCALAR_NAMES)),
                               n_input=ck.get("n_input", pg.N_INPUT)
                               ).to(device)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        net = (model, ck, device)
        pg.log(f"Loaded {model_name} checkpoint, best epoch "
               f"{ck['best_epoch']}")
    out = pg.PG_OUT / (model_name + tag)
    for sub in ("predicted_tif", "comparison_images"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    test = meta[meta.split == "test"]
    acc_all, acc_ok = {}, {}
    old_acc = {k: ({}, {}) for k in OLD}
    per_case, pixels = [], []
    for i, r in enumerate(test.itertuples(), 1):
        row = r._asdict()
        consistent = not pg.has_flag(r.flags, pg.BROKEN_FLAGS)
        actual, valid, geo = pg.read_raster(r.tif)
        pred, thr = predict_case(model_name, row, meta, feat, cfg, net)
        if pred.shape != actual.shape:
            raise ValueError("Prediction / HEC-RAS grid mismatch")
        res = pg.accumulate(acc_all, pred, actual, valid, thr)
        if consistent:
            pg.accumulate(acc_ok, pred, actual, valid, thr)
        res.update({"year": r.year, "plan": r.plan,
                    "peak_q": r.peak_discharge, "audit_flags": r.flags,
                    "consistent": consistent})
        per_case.append(res)
        pg.write_geotiff(out / "predicted_tif" /
                         f"Year{r.year}_Plan{r.plan}_predicted.tif",
                         np.where(pred > thr, pred, pg.NODATA), geo)
        comparison_png(out / "comparison_images" /
                       f"Year{r.year}_Plan{r.plan}_comparison.png",
                       actual, valid, pred, thr, feat["crop"],
                       f"{model_name} | Year{r.year} Plan{r.plan} | "
                       f"Q={r.peak_discharge:.0f} m3/s | MAE {res['MAE_m']:.3f}"
                       f" m | RMSE {res['RMSE_m']:.3f} m | extent CSI "
                       f"{res['extent_CSI']:.3f}")
        old_pred = {}
        if compare_old:
            for name, rel in OLD.items():
                f = pg.PROJECT / rel / f"Year{r.year}_Plan{r.plan}_predicted.tif"
                if f.exists():
                    try:
                        p_old, pv, g_old = pg.read_raster(f)
                    except Exception as exc:          # unreadable file
                        pg.log(f"  could not read {f}: {exc}")
                        continue
                    if p_old.shape != actual.shape or (
                            pg.HAVE_RASTERIO and
                            g_old["transform"] != geo["transform"]):
                        raise ValueError(f"{f} is not on the HEC-RAS grid")
                    old_pred[name] = p_old
                    pg.accumulate(old_acc[name][0], p_old, actual, valid,
                                  0.0)
                    if consistent:
                        pg.accumulate(old_acc[name][1], p_old, actual, valid,
                                      0.0)
        sel, tags = pixel_selection(actual, valid)
        for (rr, cc), sel_tag in zip(sel, tags):
            item = {"year": r.year, "plan": r.plan, "row": rr, "col": cc,
                    "selection": sel_tag, "HEC-RAS_depth_m": actual[rr, cc],
                    f"{model_name}_m": pred[rr, cc],
                    f"{model_name}_error_m": pred[rr, cc] - actual[rr, cc]}
            for name, p_old in old_pred.items():
                item[f"{name}_m"] = p_old[rr, cc]
            pixels.append(item)
        pg.log(f"[{i}/{len(test)}] Year{r.year} Plan{r.plan} "
               f"{'' if consistent else '(FLAGGED) '}| valid "
               f"{res['valid_pixels']:,} | MAE {res['MAE_m']:.3f} RMSE "
               f"{res['RMSE_m']:.3f} | union MAE {res['MAE_union_m']:.3f} | "
               f"CSI {res['extent_CSI']:.3f}")

    pd.DataFrame(per_case).to_csv(out / "per_case_metrics.csv", index=False)
    pd.DataFrame(pixels).to_csv(out / "selected_pixels.csv", index=False)
    overall, bins = [], []
    for subset, acc in (("all_20", acc_all), ("consistent_18", acc_ok)):
        s, b = pg.summarize(acc)
        overall.append({"model": model_name + tag, "subset": subset, **s})
        bins += [{"model": model_name + tag, "subset": subset, **x}
                 for x in b]
    for name, (a_all, a_ok) in old_acc.items():
        for subset, acc in (("all_20", a_all), ("consistent_18", a_ok)):
            if acc:
                s, b = pg.summarize(acc)
                s = {k: (v if k in ("valid_pixels", "MAE_m", "RMSE_m")
                         else np.nan) for k, v in s.items()}
                overall.append({"model": name + " (uses GT mask)",
                                "subset": subset, **s})
                bins += [{"model": name, "subset": subset, **x}
                         for x in b if x["depth_range"] in pg.BIN_LABELS]
    ov = pd.DataFrame(overall)
    ov.to_csv(out / "overall_metrics.csv", index=False)
    pd.DataFrame(bins).to_csv(out / "depth_range_metrics.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n================ TEST RESULTS ================")
    print(ov[["model", "subset", "valid_pixels", "MAE_m", "RMSE_m",
              "MAE_union_m", "RMSE_union_m", "extent_CSI"]]
          .round(4).to_string(index=False))
    bd = pd.DataFrame(bins)
    print("\nDepth-wise MAE (m), all 20 cases, GT-valid pixels:")
    print(bd[bd.subset == "all_20"].pivot(index="depth_range",
                                         columns="model", values="MAE_m")
          .round(3).to_string())
    print(f"\nSaved results in {out}")


def compare():
    rows = []
    for f in sorted(pg.PG_OUT.glob("*/overall_metrics.csv")):
        rows.append(pd.read_csv(f))
    if not rows:
        print("No evaluated PG models yet."); return
    df = pd.concat(rows).drop_duplicates(["model", "subset"])
    df.to_csv(pg.PG_OUT / "model_comparison.csv", index=False)
    print(df[["model", "subset", "valid_pixels", "MAE_m", "RMSE_m",
              "MAE_union_m", "RMSE_union_m", "extent_CSI"]]
          .round(4).to_string(index=False))
    print(f"Saved {pg.PG_OUT / 'model_comparison.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "unet", "deeplab"])
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--tag", default="", help="same --tag as train_pg.py")
    ap.add_argument("--no-old", action="store_true",
                    help="skip reading the old models' prediction rasters")
    a = ap.parse_args()
    if a.model:
        evaluate(a.model, compare_old=not a.no_old, tag=a.tag)
    if a.compare:
        compare()
