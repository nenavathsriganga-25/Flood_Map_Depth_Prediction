from pathlib import Path
import re
import math

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("Flood_Depth_Prediction")
META = ROOT / "metadata/dataset.csv"
TEST = ROOT / "splits/test.csv"
CHECKPOINT = ROOT / "outputs/unet/models/unet_depth_best_v2.pth"
OUT = ROOT / "outputs/unet/full_raster_evaluation_v2"

PATCH = 256
STRIDE = 192
BASE = 16
DEVICE = torch.device("cpu")
torch.set_num_threads(10)


def clean(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def column(df, names):
    cols = {clean(c): c for c in df.columns}
    for name in names:
        if clean(name) in cols:
            return cols[clean(name)]
    raise ValueError(f"Missing columns {names}: {list(df.columns)}")


def num(v):
    m = re.search(r"\d+", str(v))
    if not m:
        raise ValueError(f"Cannot read number from {v}")
    return int(m.group())


def resolve_path(value):
    p = Path(str(value))
    if p.exists():
        return p.resolve()
    p = ROOT / str(value)
    if p.exists():
        return p.resolve()
    raise FileNotFoundError(value)


def get_test_records():
    meta = pd.read_csv(META)
    split = pd.read_csv(TEST)

    my = column(meta, ["year", "year_id"])
    mp = column(meta, ["plan", "plan_id"])
    sy = column(split, ["year", "year_id"])
    sp = column(split, ["plan", "plan_id"])

    lookup = {}
    for _, row in meta.iterrows():
        key = (num(row[my]), num(row[mp]))
        if key not in lookup:
            lookup[key] = row.to_dict()

    records = []
    for _, row in split.iterrows():
        key = (num(row[sy]), num(row[sp]))
        if key not in lookup:
            raise ValueError(f"Year{key[0]} Plan{key[1]} missing in metadata")
        records.append(lookup[key])

    return records, meta


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        g = 4 if b >= 4 else 1
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.GroupNorm(g, b),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.GroupNorm(g, b),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.e1 = Block(3, BASE)
        self.e2 = Block(BASE, BASE * 2)
        self.e3 = Block(BASE * 2, BASE * 4)
        self.e4 = Block(BASE * 4, BASE * 8)
        self.mid = Block(BASE * 8, BASE * 16)
        self.d4 = Block(BASE * 24, BASE * 8)
        self.d3 = Block(BASE * 12, BASE * 4)
        self.d2 = Block(BASE * 6, BASE * 2)
        self.d1 = Block(BASE * 3, BASE)
        self.out = nn.Conv2d(BASE, 1, 1)

    def up(self, x, skip):
        x = F.interpolate(
            x, size=skip.shape[-2:],
            mode="bilinear", align_corners=False
        )
        return torch.cat([x, skip], dim=1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.e3(self.pool(b))
        d = self.e4(self.pool(c))
        z = self.mid(self.pool(d))
        z = self.d4(self.up(z, d))
        z = self.d3(self.up(z, c))
        z = self.d2(self.up(z, b))
        z = self.d1(self.up(z, a))
        return F.softplus(self.out(z))


def tile_starts(length):
    if length <= PATCH:
        return [0]
    vals = list(range(0, length - PATCH + 1, STRIDE))
    if vals[-1] != length - PATCH:
        vals.append(length - PATCH)
    return vals


@torch.no_grad()
def predict_full(model, inputs, scale):
    _, h, w = inputs.shape
    total = np.zeros((h, w), np.float32)
    count = np.zeros((h, w), np.uint16)

    for top in tile_starts(h):
        for left in tile_starts(w):
            bottom = min(top + PATCH, h)
            right = min(left + PATCH, w)
            ph, pw = bottom - top, right - left

            patch = np.zeros((3, PATCH, PATCH), np.float32)
            patch[:, :ph, :pw] = inputs[:, top:bottom, left:right]

            pred = model(
                torch.from_numpy(patch[None]).to(DEVICE)
            ).cpu().numpy()[0, 0, :ph, :pw] * scale

            total[top:bottom, left:right] += pred
            count[top:bottom, left:right] += 1

    return total / np.maximum(count, 1)


def main():
    (OUT / "predicted_tif").mkdir(parents=True, exist_ok=True)
    (OUT / "comparison_images").mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT.exists():
        raise FileNotFoundError("Run train_unet.py first.")

    ckpt = torch.load(
        CHECKPOINT, map_location=DEVICE, weights_only=False
    )
    model = UNet().to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    qmean = float(ckpt["q_mean"])
    qstd = float(ckpt["q_std"])
    scale = float(ckpt["depth_scale"])

    records, metadata = get_test_records()
    raster_col = column(
        metadata, ["depth_path", "tif_path", "raster_path",
                   "dem_path", "depth_tif", "tif"]
    )
    discharge_col = column(
        metadata, ["discharge", "peak_discharge", "flow", "flow_rate", "q"]
    )
    year_col = column(metadata, ["year", "year_id"])
    plan_col = column(metadata, ["plan", "plan_id"])

    results = []
    all_actual = []
    all_pred = []

    print("Evaluating", len(records), "test cases...")

    for i, row in enumerate(records, 1):
        year = num(row[year_col])
        plan = num(row[plan_col])
        path = resolve_path(row[raster_col])
        discharge = float(row[discharge_col])

        with rasterio.open(path) as src:
            actual = src.read(1).astype(np.float32)
            profile = src.profile.copy()
            nodata = src.nodata

        valid = np.isfinite(actual)
        if nodata is not None:
            valid &= actual != nodata
        valid &= actual >= 0
        actual[~valid] = 0

        h, w = actual.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x = xx / max(w - 1, 1) * 2 - 1
        y = yy / max(h - 1, 1) * 2 - 1
        qn = (np.log1p(discharge) - qmean) / max(qstd, 1e-6)

        inputs = np.stack([
            x, y, np.full((h, w), qn, np.float32)
        ])

        pred = np.maximum(predict_full(model, inputs, scale), 0)
        err = pred[valid] - actual[valid]

        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_tot = float(np.sum(
            (actual[valid] - actual[valid].mean()) ** 2
        ))
        r2 = 1 - float(np.sum(err ** 2)) / ss_tot if ss_tot else float("nan")

        results.append({
            "year": year,
            "plan": plan,
            "valid_pixels": int(valid.sum()),
            "MAE_m": mae,
            "RMSE_m": rmse,
            "R2": r2
        })

        all_actual.append(actual[valid])
        all_pred.append(pred[valid])

        out_profile = profile.copy()
        out_profile.update(
            dtype="float32", count=1, nodata=-9999.0, compress="lzw"
        )
        output = pred.astype(np.float32)
        output[~valid] = -9999.0

        with rasterio.open(
            OUT / "predicted_tif" /
            f"Year{year}_Plan{plan}_predicted.tif",
            "w", **out_profile
        ) as dst:
            dst.write(output, 1)

        vmax = max(1.0, float(np.percentile(actual[valid], 99.5)))
        a = np.where(valid, actual, np.nan)
        p = np.where(valid, pred, np.nan)
        e = np.where(valid, pred - actual, np.nan)
        lim = max(0.5, float(np.percentile(np.abs(err), 98)))

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        im = axes[0].imshow(a, cmap="Blues", vmin=0, vmax=vmax)
        axes[0].set_title("Actual HEC-RAS depth")
        fig.colorbar(im, ax=axes[0])
        im = axes[1].imshow(p, cmap="Blues", vmin=0, vmax=vmax)
        axes[1].set_title("U-Net predicted depth")
        fig.colorbar(im, ax=axes[1])
        im = axes[2].imshow(e, cmap="RdBu_r", vmin=-lim, vmax=lim)
        axes[2].set_title("Prediction error (m)")
        fig.colorbar(im, ax=axes[2])

        for ax in axes:
            ax.set_axis_off()

        fig.suptitle(
            f"Year{year} Plan{plan} | MAE={mae:.3f} m | "
            f"RMSE={rmse:.3f} m | R2={r2:.3f}"
        )
        fig.tight_layout()
        fig.savefig(
            OUT / "comparison_images" /
            f"Year{year}_Plan{plan}_comparison.png",
            dpi=150
        )
        plt.close(fig)

        print(
            f"{i}/{len(records)} Year{year} Plan{plan} | "
            f"MAE={mae:.4f} | RMSE={rmse:.4f} | R2={r2:.4f}"
        )

    df = pd.DataFrame(results)
    df.to_csv(OUT / "per_case_metrics.csv", index=False)

    actual_all = np.concatenate(all_actual)
    pred_all = np.concatenate(all_pred)
    errors = pred_all - actual_all
    ss_tot = np.sum((actual_all - actual_all.mean()) ** 2)

    overall = {
        "test_cases": len(records),
        "valid_pixels": len(actual_all),
        "MAE_m": float(np.mean(np.abs(errors))),
        "RMSE_m": float(np.sqrt(np.mean(errors ** 2))),
        "R2": float(1 - np.sum(errors ** 2) / ss_tot),
        "best_training_epoch": int(ckpt["best_epoch"])
    }

    pd.DataFrame([overall]).to_csv(
        OUT / "overall_metrics.csv", index=False
    )

    print("\n========== FULL RASTER RESULTS ==========")
    for key, value in overall.items():
        print(f"{key}: {value}")
    print("\nResults saved in:", OUT.resolve())


if __name__ == "__main__":
    main()
