from pathlib import Path
import random
import re
import time

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

# Always resolve paths relative to this script, regardless of the terminal's
# current working directory.
ROOT = Path(__file__).resolve().parent
META = ROOT / "metadata" / "dataset.csv"
TRAIN = ROOT / "splits" / "train.csv"
VAL = ROOT / "splits" / "val.csv"

OUT = ROOT / "outputs" / "unet"
MODEL_DIR = OUT / "models"
METRIC_DIR = OUT / "metrics"

# Keep the existing checkpoint untouched.
CHECKPOINT = MODEL_DIR / "unet_depth_best_v2.pth"

PATCH = 256
PATCHES_PER_CASE = 8
BATCH_SIZE = 4
EPOCHS = 30
BASE = 16
PATIENCE = 7
SEED = 42
NUM_THREADS = 6
DEVICE = torch.device("cpu")

DEPTH_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, np.inf])
DEPTH_BIN_NAMES = ["0-0.5", "0.5-1", "1-2", "2-3", "3-5", ">5"]


def clean(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def column(df, names):
    cols = {clean(c): c for c in df.columns}
    for name in names:
        if clean(name) in cols:
            return cols[clean(name)]
    raise ValueError(f"Cannot find columns {names}; available: {list(df.columns)}")


def num(value):
    match = re.search(r"\d+", str(value))
    if not match:
        raise ValueError(f"Cannot read integer from {value}")
    return int(match.group())


def resolve_path(value):
    p = Path(str(value)).expanduser()
    if p.is_absolute() and p.exists():
        return p.resolve()
    if p.exists():
        return p.resolve()

    # Metadata paths may start with "Flood_Depth_Prediction/".
    parts = p.parts
    if parts and parts[0] == ROOT.name:
        p = Path(*parts[1:])
    candidate = ROOT / p
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve raster path: {value}")


def get_records(split_file, metadata):
    split = pd.read_csv(split_file)
    sy = column(split, ["year", "year_id"])
    sp = column(split, ["plan", "plan_id"])
    my = column(metadata, ["year", "year_id"])
    mp = column(metadata, ["plan", "plan_id"])

    lookup = {}
    for _, row in metadata.iterrows():
        key = (num(row[my]), num(row[mp]))
        if key in lookup:
            raise ValueError(f"Duplicate metadata entry for Year{key[0]} Plan{key[1]}")
        lookup[key] = row.to_dict()

    records = []
    for _, row in split.iterrows():
        key = (num(row[sy]), num(row[sp]))
        if key not in lookup:
            raise ValueError(f"Year{key[0]} Plan{key[1]} missing from metadata")
        records.append(lookup[key])
    return records


def load_cases(records, raster_col, discharge_col, year_col, plan_col):
    cases = []
    for i, row in enumerate(records, 1):
        path = resolve_path(row[raster_col])
        with rasterio.open(path) as src:
            depth = src.read(1).astype(np.float32)
            nodata = src.nodata

        valid = np.isfinite(depth)
        if nodata is not None:
            valid &= depth != nodata
        valid &= depth >= 0

        if not valid.any():
            raise ValueError(f"No valid pixels in {path}")

        h, w = depth.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x = xx / max(w - 1, 1) * 2.0 - 1.0
        y = yy / max(h - 1, 1) * 2.0 - 1.0

        discharge = float(row[discharge_col])
        if not np.isfinite(discharge) or discharge < 0:
            raise ValueError(f"Invalid discharge for {path}: {discharge}")

        depth[~valid] = 0.0
        bin_positions = []
        for lo, hi in zip(DEPTH_EDGES[:-1], DEPTH_EDGES[1:]):
            positions = np.flatnonzero(valid & (depth >= lo) & (depth < hi))
            bin_positions.append(positions)

        cases.append({
            "depth": depth,
            "valid": valid,
            "x": x,
            "y": y,
            "logq": float(np.log1p(discharge)),
            "year": num(row[year_col]),
            "plan": num(row[plan_col]),
            "bin_positions": bin_positions,
            "path": str(path),
        })
        print(
            f"Loaded {i}/{len(records)}: Year{num(row[year_col])} "
            f"Plan{num(row[plan_col])} | valid={valid.sum():,} "
            f"| depth max={depth[valid].max():.3f} m"
        )
    return cases


def extract_patch(case, cy, cx, qmean, qstd):
    depth = case["depth"]
    valid = case["valid"]
    h, w = depth.shape

    top = min(max(int(cy) - PATCH // 2, 0), max(h - PATCH, 0))
    left = min(max(int(cx) - PATCH // 2, 0), max(w - PATCH, 0))
    bottom = min(top + PATCH, h)
    right = min(left + PATCH, w)
    ph, pw = bottom - top, right - left

    mask = np.zeros((PATCH, PATCH), np.float32)
    target = np.zeros((PATCH, PATCH), np.float32)
    inputs = np.zeros((3, PATCH, PATCH), np.float32)

    mask[:ph, :pw] = valid[top:bottom, left:right]
    target[:ph, :pw] = depth[top:bottom, left:right]
    inputs[0, :ph, :pw] = case["x"][top:bottom, left:right]
    inputs[1, :ph, :pw] = case["y"][top:bottom, left:right]
    inputs[2, :ph, :pw] = (case["logq"] - qmean) / max(qstd, 1e-6)

    return inputs, target[None], mask[None]


def sample_training_patch(case, qmean, qstd, rng):
    # Choose a depth band first, so rare shallow/deep targets are deliberately
    # seen rather than being overwhelmed by the most common depth band.
    available = [i for i, p in enumerate(case["bin_positions"]) if len(p)]
    if not available:
        raise ValueError("No valid depth bins in a training case")

    for _ in range(20):
        band = rng.choice(available)
        positions = case["bin_positions"][band]
        idx = int(positions[rng.randrange(len(positions))])
        cy, cx = divmod(idx, case["depth"].shape[1])
        x, y, mask = extract_patch(case, cy, cx, qmean, qstd)
        if mask.mean() >= 0.03:
            return x, y, mask

    # Fallback: choose any valid pixel.
    valid_positions = np.flatnonzero(case["valid"])
    idx = int(valid_positions[rng.randrange(len(valid_positions))])
    cy, cx = divmod(idx, case["depth"].shape[1])
    return extract_patch(case, cy, cx, qmean, qstd)


def make_fixed_validation_patches(cases, qmean, qstd):
    # Fixed, depth-stratified validation patches make epoch-to-epoch
    # comparisons meaningful. No random resampling during validation.
    validation = []
    for case in cases:
        for band, positions in enumerate(case["bin_positions"]):
            if len(positions) == 0:
                continue
            count = min(2, len(positions))
            indices = np.linspace(0, len(positions) - 1, count, dtype=int)
            for position_index in indices:
                idx = int(positions[position_index])
                cy, cx = divmod(idx, case["depth"].shape[1])
                patch = extract_patch(case, cy, cx, qmean, qstd)
                if patch[2].sum() > 0:
                    validation.append(patch)
    return validation


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        groups = 4 if b >= 4 else 1
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.GroupNorm(groups, b),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.GroupNorm(groups, b),
            nn.ReLU(inplace=True),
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
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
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


def loss_fn(pred, target_norm, mask, depth_scale):
    # Weight pixels using depth in metres, not normalized target depth.
    target_m = target_norm * depth_scale
    weights = 1.0 + torch.clamp(target_m, min=0.0, max=5.0) / 2.0

    pixel_loss = F.smooth_l1_loss(
        pred, target_norm, reduction="none", beta=0.10
    )
    weighted_mask = weights * mask
    return (pixel_loss * weighted_mask).sum() / weighted_mask.sum().clamp_min(1.0)


@torch.no_grad()
def validate(model, patches, scale):
    model.eval()
    abs_error_sum = 0.0
    sq_error_sum = 0.0
    count = 0

    for start in range(0, len(patches), BATCH_SIZE):
        batch = patches[start:start + BATCH_SIZE]
        xs = np.stack([item[0] for item in batch])
        ys = np.stack([item[1] for item in batch])
        ms = np.stack([item[2] for item in batch])

        xb = torch.from_numpy(xs).to(DEVICE)
        pred = model(xb).cpu().numpy() * scale

        actual = ys
        valid = ms > 0.5
        errors = pred[valid] - actual[valid]

        abs_error_sum += float(np.abs(errors).sum())
        sq_error_sum += float(np.square(errors).sum())
        count += int(valid.sum())

    mae = abs_error_sum / max(count, 1)
    rmse = np.sqrt(sq_error_sum / max(count, 1))
    return float(mae), float(rmse), count


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(NUM_THREADS)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(META)
    train_records = get_records(TRAIN, metadata)
    val_records = get_records(VAL, metadata)

    raster_col = column(
        metadata, ["depth_path", "tif_path", "raster_path",
                   "dem_path", "depth_tif", "tif"]
    )
    discharge_col = column(
        metadata, ["peak_discharge", "discharge", "flow", "flow_rate", "q"]
    )
    year_col = column(metadata, ["year", "year_id"])
    plan_col = column(metadata, ["plan", "plan_id"])

    print("Training cases:", len(train_records))
    print("Validation cases:", len(val_records))
    print("Raster column:", raster_col)
    print("Discharge column:", discharge_col)

    print("\nLoading training rasters...")
    train_cases = load_cases(
        train_records, raster_col, discharge_col, year_col, plan_col
    )
    print("\nLoading validation rasters...")
    val_cases = load_cases(
        val_records, raster_col, discharge_col, year_col, plan_col
    )

    qvalues = np.array([case["logq"] for case in train_cases], dtype=np.float64)
    qmean = float(qvalues.mean())
    qstd = float(qvalues.std() + 1e-6)

    # Robust target scale from training pixels only.
    depth_samples = np.concatenate([
        case["depth"][case["valid"]][::20] for case in train_cases
    ])
    depth_scale = max(float(np.percentile(depth_samples, 99.5)), 1.0)

    print("\nNormalization:")
    print(f"Log discharge mean: {qmean:.6f}")
    print(f"Log discharge std:  {qstd:.6f}")
    print(f"Depth scale:        {depth_scale:.6f} m")

    print("\nPreparing fixed validation patches...")
    val_patches = make_fixed_validation_patches(val_cases, qmean, qstd)
    print("Fixed validation patches:", len(val_patches))

    model = UNet().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0003, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )

    rng = random.Random(SEED + 1)
    best_mae = float("inf")
    best_epoch = 0
    patience_count = 0
    history = []

    print("\n========== IMPROVED U-NET TRAINING STARTED ==========")
    print("Device:", DEVICE)
    print("Patches per training case per epoch:", PATCHES_PER_CASE)
    print("Batch size:", BATCH_SIZE)
    print("Checkpoint:", CHECKPOINT)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        start_time = time.time()

        case_ids = [
            i for i in range(len(train_cases))
            for _ in range(PATCHES_PER_CASE)
        ]
        rng.shuffle(case_ids)

        total_loss = 0.0
        steps = 0

        for offset in range(0, len(case_ids), BATCH_SIZE):
            ids = case_ids[offset:offset + BATCH_SIZE]
            batch = [
                sample_training_patch(train_cases[i], qmean, qstd, rng)
                for i in ids
            ]

            xb = torch.from_numpy(np.stack([p[0] for p in batch])).to(DEVICE)
            y_m = np.stack([p[1] for p in batch])
            yb = torch.from_numpy(y_m / depth_scale).to(DEVICE)
            mb = torch.from_numpy(np.stack([p[2] for p in batch])).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = loss_fn(prediction, yb, mb, depth_scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        train_loss = total_loss / max(steps, 1)
        val_mae, val_rmse, val_pixels = validate(
            model, val_patches, depth_scale
        )
        scheduler.step(val_mae)
        elapsed = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.5f} | "
            f"Val MAE: {val_mae:.4f} m | "
            f"Val RMSE: {val_rmse:.4f} m | "
            f"Val pixels: {val_pixels:,} | "
            f"LR: {current_lr:.6g} | Time: {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae_m": val_mae,
            "val_rmse_m": val_rmse,
            "validation_pixels": val_pixels,
            "learning_rate": current_lr,
        })
        pd.DataFrame(history).to_csv(
            METRIC_DIR / "training_history_v2.csv", index=False
        )

        if val_mae < best_mae:
            best_mae = val_mae
            best_epoch = epoch
            patience_count = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "q_mean": qmean,
                "q_std": qstd,
                "depth_scale": depth_scale,
                "base_channels": BASE,
                "best_epoch": best_epoch,
                "validation_mae_m": best_mae,
                "training_version": 2,
                "input_channels": ["normalized_x", "normalized_y",
                                   "normalized_log1p_peak_discharge"],
                "depth_bins_m": ["0-0.5", "0.5-1", "1-2", "2-3", "3-5", ">5"],
            }, CHECKPOINT)
            print("  Saved new best checkpoint.")
        else:
            patience_count += 1

        if patience_count >= PATIENCE:
            print("Early stopping.")
            break

    print("\nTraining finished.")
    print("Best epoch:", best_epoch)
    print(f"Best validation MAE: {best_mae:.4f} m")
    print("New checkpoint:", CHECKPOINT)
    print("The original unet_depth_best.pth was not modified.")


if __name__ == "__main__":
    main()
