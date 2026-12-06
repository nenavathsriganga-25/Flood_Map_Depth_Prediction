from pathlib import Path
import re, random, time, math

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("Flood_Depth_Prediction")
META = ROOT / "metadata/dataset.csv"
TRAIN = ROOT / "splits/train.csv"
VAL = ROOT / "splits/val.csv"

OUT = ROOT / "outputs/unet"
MODEL_DIR = OUT / "models"
METRIC_DIR = OUT / "metrics"

PATCH = 256
PATCHES_PER_CASE = 4
BATCH_SIZE = 4
EPOCHS = 25
BASE = 16
PATIENCE = 6
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(10)
DEVICE = torch.device("cpu")


def clean(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def column(df, names):
    cols = {clean(c): c for c in df.columns}
    for name in names:
        if clean(name) in cols:
            return cols[clean(name)]
    raise ValueError(
        f"Cannot find columns {names}. Available: {list(df.columns)}"
    )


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


def get_records(split_file, metadata):
    split = pd.read_csv(split_file)
    yc = column(split, ["year", "year_id"])
    pc = column(split, ["plan", "plan_id"])
    my = column(metadata, ["year", "year_id"])
    mp = column(metadata, ["plan", "plan_id"])

    lookup = {}
    for _, row in metadata.iterrows():
        key = (num(row[my]), num(row[mp]))
        if key not in lookup:
            lookup[key] = row.to_dict()

    records = []
    for _, row in split.iterrows():
        key = (num(row[yc]), num(row[pc]))
        if key not in lookup:
            raise ValueError(f"Year{key[0]} Plan{key[1]} missing in metadata")
        records.append(lookup[key])
    return records


def find_columns(records):
    df = pd.DataFrame(records)
    raster_col = column(
        df, ["depth_path", "tif_path", "raster_path",
             "dem_path", "depth_tif", "tif"]
    )
    discharge_col = column(
        df, ["discharge", "peak_discharge", "flow", "flow_rate", "q"]
    )
    year_col = column(df, ["year", "year_id"])
    plan_col = column(df, ["plan", "plan_id"])
    return raster_col, discharge_col, year_col, plan_col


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
            raise ValueError(f"No valid pixels: {path}")

        h, w = depth.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x = xx / max(w - 1, 1) * 2 - 1
        y = yy / max(h - 1, 1) * 2 - 1

        discharge = float(row[discharge_col])
        if not np.isfinite(discharge) or discharge < 0:
            raise ValueError(f"Invalid discharge in {path}")

        depth[~valid] = 0

        cases.append({
            "depth": depth,
            "valid": valid,
            "x": x,
            "y": y,
            "logq": np.log1p(discharge),
            "year": num(row[year_col]),
            "plan": num(row[plan_col]),
            "valid_flat": np.flatnonzero(valid),
            "deep_flat": np.flatnonzero(valid & (depth >= 1.0)),
            "path": str(path)
        })

        print(
            f"Loaded {i}/{len(records)}: "
            f"Year{num(row[year_col])} Plan{num(row[plan_col])} "
            f"| valid pixels={valid.sum():,}"
        )

    return cases


def sample_patch(case, qmean, qstd, rng):
    depth = case["depth"]
    valid = case["valid"]
    h, w = depth.shape

    deep = case["deep_flat"]
    use_deep = len(deep) > 0 and rng.random() < 0.65
    candidates = deep if use_deep else case["valid_flat"]

    for _ in range(12):
        idx = int(candidates[rng.randrange(len(candidates))])
        cy, cx = divmod(idx, w)

        top = min(max(cy - PATCH // 2, 0), max(h - PATCH, 0))
        left = min(max(cx - PATCH // 2, 0), max(w - PATCH, 0))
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
        inputs[2, :ph, :pw] = (
            case["logq"] - qmean
        ) / max(qstd, 1e-6)

        if mask.mean() >= 0.05:
            return inputs, target[None], mask[None]

    return inputs, target[None], mask[None]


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


def loss_fn(pred, target, mask):
    weights = 1.0 + torch.clamp(target, 0, 5) / 2.0
    loss = F.smooth_l1_loss(
        pred, target, reduction="none", beta=0.15
    )
    weighted_mask = weights * mask
    return (
        (loss * weighted_mask).sum()
        / weighted_mask.sum().clamp_min(1)
    )


@torch.no_grad()
def validate(model, cases, qmean, qstd, scale, rng):
    model.eval()
    errors = []
    for case in cases:
        for _ in range(2):
            x, y, m = sample_patch(case, qmean, qstd, rng)
            pred = model(
                torch.from_numpy(x[None]).to(DEVICE)
            ).cpu().numpy()[0, 0] * scale

            mask = m[0] > 0.5
            errors.append((pred[mask] - y[0][mask]).astype(np.float64))

    errors = np.concatenate(errors)
    return (
        float(np.mean(np.abs(errors))),
        float(np.sqrt(np.mean(errors ** 2)))
    )


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(META)
    train_records = get_records(TRAIN, metadata)
    val_records = get_records(VAL, metadata)

    raster_col, discharge_col, year_col, plan_col = find_columns(
        train_records
    )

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

    qvalues = np.array([c["logq"] for c in train_cases])
    qmean = float(qvalues.mean())
    qstd = float(qvalues.std() + 1e-6)

    depth_sample = np.concatenate([
        c["depth"][c["valid"]][::20] for c in train_cases
    ])
    scale = max(float(np.percentile(depth_sample, 99.5)), 1.0)

    print("\nNormalization:")
    print("Log discharge mean:", qmean)
    print("Log discharge std:", qstd)
    print("Depth scale:", scale)

    model = UNet().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0005, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    rng_train = random.Random(SEED + 1)
    rng_val = random.Random(SEED + 2)
    best_loss = float("inf")
    best_epoch = 0
    patience = 0
    history = []

    print("\n========== U-NET TRAINING STARTED ==========")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        start = time.time()

        ids = [
            i for i in range(len(train_cases))
            for _ in range(PATCHES_PER_CASE)
        ]
        rng_train.shuffle(ids)

        total_loss = 0.0
        steps = 0

        for pos in range(0, len(ids), BATCH_SIZE):
            batch_ids = ids[pos:pos + BATCH_SIZE]
            xs, ys, ms = [], [], []

            for i in batch_ids:
                x, y, m = sample_patch(
                    train_cases[i], qmean, qstd, rng_train
                )
                xs.append(x)
                ys.append(y / scale)
                ms.append(m)

            xb = torch.from_numpy(np.stack(xs)).to(DEVICE)
            yb = torch.from_numpy(np.stack(ys)).to(DEVICE)
            mb = torch.from_numpy(np.stack(ms)).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            steps += 1

        train_loss = total_loss / max(steps, 1)
        val_mae, val_rmse = validate(
            model, val_cases, qmean, qstd, scale, rng_val
        )
        scheduler.step(val_mae)

        elapsed = time.time() - start
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.5f} | "
            f"Val MAE: {val_mae:.4f} m | "
            f"Val RMSE: {val_rmse:.4f} m | "
            f"Time: {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae_m": val_mae,
            "val_rmse_m": val_rmse
        })
        pd.DataFrame(history).to_csv(
            METRIC_DIR / "training_history.csv", index=False
        )

        if val_mae < best_loss:
            best_loss = val_mae
            best_epoch = epoch
            patience = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "q_mean": qmean,
                "q_std": qstd,
                "depth_scale": scale,
                "base_channels": BASE,
                "best_epoch": best_epoch
            }, MODEL_DIR / "unet_depth_best.pth")
            print("  Saved best model.")
        else:
            patience += 1

        if patience >= PATIENCE:
            print("Early stopping.")
            break

    print("\nTraining finished.")
    print("Best epoch:", best_epoch)
    print("Best validation MAE:", best_loss)
    print("Model saved:", MODEL_DIR / "unet_depth_best.pth")


if __name__ == "__main__":
    main()
