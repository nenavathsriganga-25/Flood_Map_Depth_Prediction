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

ROOT = Path(__file__).resolve().parent
META = ROOT / 'metadata/dataset.csv'
TRAIN = ROOT / 'splits/train.csv'
VAL = ROOT / 'splits/val.csv'
OUT = ROOT / 'outputs/unet'
MODEL_DIR = OUT / 'models'
METRIC_DIR = OUT / 'metrics'
SOURCE_CHECKPOINT = MODEL_DIR / 'unet_depth_best_v2.pth'
CHECKPOINT = MODEL_DIR / 'unet_depth_best_v3.pth'
PATCH = 256
PATCHES_PER_CASE = 6
BATCH_SIZE = 2
EPOCHS = 20
PATIENCE = 6
BASE = 16
SEED = 43
DEVICE = torch.device('cpu')
DEPTH_EDGES = np.array([0., .5, 1., 2., 3., 5., np.inf])


def clean(value):
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


def column(df, names):
    cols = {clean(c): c for c in df.columns}
    for name in names:
        if clean(name) in cols:
            return cols[clean(name)]
    raise ValueError(f'Cannot find {names}; available: {list(df.columns)}')


def num(value):
    match = re.search(r'\d+', str(value))
    if not match:
        raise ValueError(f'Invalid year/plan: {value}')
    return int(match.group())


def resolve_path(value):
    # Supports Windows-style paths saved in dataset.csv on macOS.
    p = Path(str(value).strip().replace('\\', '/')).expanduser()
    if p.is_absolute() and p.exists():
        return p
    if p.exists():
        return p.resolve()
    if p.parts and p.parts[0] == ROOT.name:
        p = Path(*p.parts[1:])
    candidate = ROOT / p
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(f'Cannot resolve {value}')


def get_records(split_file, metadata):
    split = pd.read_csv(split_file)
    sy, sp = column(split, ['year', 'year_id']), column(split, ['plan', 'plan_id'])
    my, mp = column(metadata, ['year', 'year_id']), column(metadata, ['plan', 'plan_id'])
    lookup = {}
    for _, row in metadata.iterrows():
        key = (num(row[my]), num(row[mp]))
        if key in lookup:
            raise ValueError(f'Duplicate case {key}')
        lookup[key] = row.to_dict()
    records = []
    for _, row in split.iterrows():
        key = (num(row[sy]), num(row[sp]))
        if key not in lookup:
            raise ValueError(f'Missing case {key}')
        records.append(lookup[key])
    return records


def load_cases(records, raster_col, discharge_col, year_col, plan_col):
    cases = []
    for i, row in enumerate(records, 1):
        path = resolve_path(row[raster_col])
        with rasterio.open(path) as src:
            depth = src.read(1).astype(np.float32)
            nodata = src.nodata
        valid = np.isfinite(depth) & (depth >= 0)
        if nodata is not None:
            valid &= depth != nodata
        if not valid.any():
            raise ValueError(f'No valid depth pixels: {path}')
        depth[~valid] = 0
        q = float(row[discharge_col])
        if not np.isfinite(q) or q < 0:
            raise ValueError(f'Invalid discharge {q} in {path}')
        flat = depth.ravel()
        flat_valid = valid.ravel()
        bins = [np.flatnonzero(flat_valid & (flat >= lo) & (flat < hi))
                for lo, hi in zip(DEPTH_EDGES[:-1], DEPTH_EDGES[1:])]
        cases.append(dict(depth=depth, valid=valid, bins=bins,
                          all_valid=np.flatnonzero(flat_valid), logq=float(np.log1p(q)),
                          year=num(row[year_col]), plan=num(row[plan_col])))
        print(f'Loaded {i}/{len(records)}: Year{cases[-1]["year"]} Plan{cases[-1]["plan"]}', flush=True)
    return cases


def extract_patch(case, cy, cx, qmean, qstd):
    depth, valid = case['depth'], case['valid']
    h, w = depth.shape
    top = min(max(int(cy) - PATCH // 2, 0), max(h - PATCH, 0))
    left = min(max(int(cx) - PATCH // 2, 0), max(w - PATCH, 0))
    bottom, right = min(top + PATCH, h), min(left + PATCH, w)
    ph, pw = bottom - top, right - left
    inputs = np.zeros((3, PATCH, PATCH), np.float32)
    target = np.zeros((1, PATCH, PATCH), np.float32)
    mask = np.zeros((1, PATCH, PATCH), np.float32)
    # Generate coordinates only for the patch, not full-size x/y arrays.
    inputs[0, :ph, :pw] = (np.arange(left, right, dtype=np.float32)[None, :] / max(w - 1, 1)) * 2 - 1
    inputs[1, :ph, :pw] = (np.arange(top, bottom, dtype=np.float32)[:, None] / max(h - 1, 1)) * 2 - 1
    inputs[2, :ph, :pw] = (case['logq'] - qmean) / max(qstd, 1e-6)
    target[0, :ph, :pw] = depth[top:bottom, left:right]
    mask[0, :ph, :pw] = valid[top:bottom, left:right]
    return inputs, target, mask


def sample_training_patch(case, qmean, qstd, rng):
    # Half spatially representative, half depth-stratified.
    available = [positions for positions in case['bins'] if len(positions)]
    for _ in range(15):
        if rng.random() < .5 and available:
            positions = rng.choice(available)
        else:
            positions = case['all_valid']
        idx = int(positions[rng.randrange(len(positions))])
        cy, cx = divmod(idx, case['depth'].shape[1])
        patch = extract_patch(case, cy, cx, qmean, qstd)
        if patch[2].mean() >= .03:
            return patch
    return patch


def make_validation_patches(cases, qmean, qstd):
    # Fixed spatially distributed validation, independent of depth-bin sampling.
    patches = []
    for case in cases:
        h, w = case['depth'].shape
        ys = np.linspace(PATCH // 2, h - PATCH // 2, 3, dtype=int)
        xs = np.linspace(PATCH // 2, w - PATCH // 2, 4, dtype=int)
        for cy in ys:
            for cx in xs:
                patch = extract_patch(case, cy, cx, qmean, qstd)
                if patch[2].any():
                    patches.append(patch)
    return patches


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        groups = 4 if b >= 4 else 1
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(groups, b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(groups, b), nn.ReLU(inplace=True))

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
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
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


def loss_fn(pred, target_m, mask, scale):
    # Meter-based Huber loss, gently emphasizing deeper water.
    # v2's weight reaches 3.5x for deep pixels; v3 caps at 1.5x.
    pred_m = pred * scale
    weights = 1.0 + 0.5 * torch.clamp(target_m / 5.0, 0.0, 1.0)
    per_pixel = F.smooth_l1_loss(pred_m, target_m, beta=0.5, reduction='none')
    return (per_pixel * weights * mask).sum() / (weights * mask).sum().clamp_min(1.0)


@torch.no_grad()
def validate(model, patches, scale):
    model.eval()
    absolute = squared = 0.0
    count = 0
    for start in range(0, len(patches), BATCH_SIZE):
        batch = patches[start:start + BATCH_SIZE]
        x = torch.from_numpy(np.stack([p[0] for p in batch])).to(DEVICE)
        actual = np.stack([p[1] for p in batch])
        valid = np.stack([p[2] for p in batch]) > .5
        predicted = model(x).cpu().numpy() * scale
        error = predicted[valid] - actual[valid]
        absolute += float(np.abs(error).sum(dtype=np.float64))
        squared += float(np.square(error).sum(dtype=np.float64))
        count += int(valid.sum())
    return absolute / count, float(np.sqrt(squared / count)), count


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    if not SOURCE_CHECKPOINT.exists():
        raise FileNotFoundError(f'Missing v2 checkpoint: {SOURCE_CHECKPOINT}')
    if CHECKPOINT.exists():
        raise FileExistsError(f'Existing v3 checkpoint would be overwritten: {CHECKPOINT}')
    metadata = pd.read_csv(META)
    train_records = get_records(TRAIN, metadata)
    val_records = get_records(VAL, metadata)
    raster_col = column(metadata, ['depth_path', 'tif_path', 'raster_path', 'dem_path', 'depth_tif', 'tif'])
    discharge_col = column(metadata, ['peak_discharge', 'discharge', 'flow', 'flow_rate', 'q'])
    year_col = column(metadata, ['year', 'year_id'])
    plan_col = column(metadata, ['plan', 'plan_id'])
    print('Loading training cases...', flush=True)
    train_cases = load_cases(train_records, raster_col, discharge_col, year_col, plan_col)
    print('Loading validation cases...', flush=True)
    val_cases = load_cases(val_records, raster_col, discharge_col, year_col, plan_col)
    old = torch.load(SOURCE_CHECKPOINT, map_location='cpu', weights_only=False)
    qmean, qstd, scale = float(old['q_mean']), float(old['q_std']), float(old['depth_scale'])
    print(f'Using v2 normalization: qmean={qmean:.6f}, qstd={qstd:.6f}, scale={scale:.6f}')
    patches = make_validation_patches(val_cases, qmean, qstd)
    print(f'Fixed validation patches: {len(patches)}', flush=True)
    model = UNet().to(DEVICE)
    model.load_state_dict(old['model_state_dict'], strict=True)
    print('Loaded v2 model weights for fine-tuning.', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=3, min_lr=1e-5)
    rng = random.Random(SEED + 1)
    best_mae, best_epoch, stale = float('inf'), 0, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        started = time.time()
        model.train()
        ids = [i for i in range(len(train_cases)) for _ in range(PATCHES_PER_CASE)]
        rng.shuffle(ids)
        total_loss = 0.0
        steps = 0
        for offset in range(0, len(ids), BATCH_SIZE):
            batch = [sample_training_patch(train_cases[i], qmean, qstd, rng)
                     for i in ids[offset:offset + BATCH_SIZE]]
            x = torch.from_numpy(np.stack([p[0] for p in batch])).to(DEVICE)
            y = torch.from_numpy(np.stack([p[1] for p in batch])).to(DEVICE)
            mask = torch.from_numpy(np.stack([p[2] for p in batch])).to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y, mask, scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        mae, rmse, pixels = validate(model, patches, scale)
        scheduler.step(mae)
        history.append(dict(epoch=epoch, train_loss_m=total_loss / max(steps, 1),
                            val_mae_m=mae, val_rmse_m=rmse, val_pixels=pixels))
        pd.DataFrame(history).to_csv(METRIC_DIR / 'training_history_v3.csv', index=False)
        print(f'Epoch {epoch:02d}/{EPOCHS} | Loss={total_loss/max(steps,1):.4f} | '
              f'Val MAE={mae:.4f} m | Val RMSE={rmse:.4f} m | '
              f'Time={time.time()-started:.1f}s', flush=True)
        if mae < best_mae - 1e-4:
            best_mae, best_epoch, stale = mae, epoch, 0
            torch.save(dict(model_state_dict=model.state_dict(), q_mean=qmean, q_std=qstd,
                            depth_scale=scale, base_channels=BASE, best_epoch=best_epoch,
                            validation_mae_m=mae, training_version=3,
                            input_channels=['normalized_x', 'normalized_y', 'normalized_log1p_peak_discharge'],
                            initialized_from=str(SOURCE_CHECKPOINT.name)), CHECKPOINT)
            print('  Saved v3 best checkpoint.', flush=True)
        else:
            stale += 1
        if stale >= PATIENCE:
            print('Early stopping.', flush=True)
            break
    print(f'Finished. Best epoch: {best_epoch}; validation MAE: {best_mae:.4f} m')
    print('Saved:', CHECKPOINT)
    print('v2 checkpoint remains unchanged.')


if __name__ == '__main__':
    main()
