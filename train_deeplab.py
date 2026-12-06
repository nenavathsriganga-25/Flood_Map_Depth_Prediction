
from pathlib import Path
import csv
import random
import time

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torch.nn import BatchNorm2d


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parent

METADATA_DIR = PROJECT / "metadata"
SPLITS_DIR = PROJECT / "splits"
OUTPUT_DIR = PROJECT / "outputs"

MODEL_DIR = OUTPUT_DIR / "models"
METRICS_DIR = OUTPUT_DIR / "metrics"

METADATA_FILE = METADATA_DIR / "dataset.csv"
TRAIN_SPLIT_FILE = SPLITS_DIR / "train.csv"
VAL_SPLIT_FILE = SPLITS_DIR / "val.csv"
TEST_SPLIT_FILE = SPLITS_DIR / "test.csv"

BEST_MODEL_PATH = MODEL_DIR / "deeplabv3_depth_improved.pth"
HISTORY_PATH = METRICS_DIR / "training_history_improved.csv"

PATCH_SIZE = 256
PATCHES_PER_CASE = 4

EPOCHS = 40
PATIENCE = 7

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

RANDOM_SEED = 42

DEPTH_BINS = [
    (0.0, 0.5),
    (0.5, 1.0),
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, float("inf"))
]

DEVICE = torch.device("cpu")


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

torch.set_num_threads(4)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# SAFE BATCH NORMALIZATION
# --------------------------------------------------

class SafeBatchNorm2d(BatchNorm2d):

    def forward(self, x):

        values_per_channel = x.numel() // x.shape[1]

        if self.training and values_per_channel <= 1:

            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                False,
                self.momentum,
                self.eps
            )

        return super().forward(x)


def replace_batchnorm(module):

    for name, child in module.named_children():

        if isinstance(child, BatchNorm2d):

            replacement = SafeBatchNorm2d(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats
            )

            replacement.load_state_dict(child.state_dict())

            for parameter in replacement.parameters():
                parameter.requires_grad = parameter.requires_grad

            setattr(module, name, replacement)

        else:
            replace_batchnorm(child)


# --------------------------------------------------
# CSV HELPERS
# --------------------------------------------------

def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_field(row, possible_names):

    for name in possible_names:

        if name in row and row[name] not in ("", None):
            return row[name]

    raise KeyError(
        f"Could not find any of these columns: {possible_names}"
    )


def case_key(row):

    year = int(get_field(row, ["year", "year_id"]))
    plan = int(get_field(row, ["plan", "plan_id"]))

    return year, plan


def resolve_raster_path(value):

    path = Path(str(value).replace("\\", "/")).expanduser()

    if path.is_absolute():
        return path

    # Handle paths that already start with the project folder name.
    parts = path.parts

    if parts and parts[0] == PROJECT.name:
        path = Path(*parts[1:])

    return PROJECT / path


# --------------------------------------------------
# LOAD METADATA AND SPLITS
# --------------------------------------------------

print("\n========== LOADING DATASET ==========")

metadata_rows = read_csv(METADATA_FILE)
train_rows = read_csv(TRAIN_SPLIT_FILE)
val_rows = read_csv(VAL_SPLIT_FILE)
test_rows = read_csv(TEST_SPLIT_FILE)

metadata = {
    case_key(row): row
    for row in metadata_rows
}

train_keys = [case_key(row) for row in train_rows]
val_keys = [case_key(row) for row in val_rows]
test_keys = [case_key(row) for row in test_rows]

if len(train_keys) != 70:
    raise ValueError(
        f"Expected 70 training cases, found {len(train_keys)}"
    )

if len(val_keys) != 10:
    raise ValueError(
        f"Expected 10 validation cases, found {len(val_keys)}"
    )

if len(test_keys) != 20:
    raise ValueError(
        f"Expected 20 test cases, found {len(test_keys)}"
    )

if set(train_keys) & set(val_keys):
    raise ValueError("Training and validation cases overlap.")

if set(train_keys) & set(test_keys):
    raise ValueError("Training and test cases overlap.")

if set(val_keys) & set(test_keys):
    raise ValueError("Validation and test cases overlap.")

for key in train_keys + val_keys:
    if key not in metadata:
        raise ValueError(f"Case {key} missing from metadata/dataset.csv")

print("Training cases:", len(train_keys))
print("Validation cases:", len(val_keys))
print("Test cases reserved for later:", len(test_keys))


# --------------------------------------------------
# LOAD RASTER CASE
# --------------------------------------------------

def load_case(key):

    row = metadata[key]

    year, plan = key

    # The project metadata's dem_path points to the
    # HEC-RAS maximum flood-depth TIFF used as the target.
    raster_path = resolve_raster_path(
        get_field(row, ["dem_path", "depth_tif", "tif_path"])
    )

    if not raster_path.exists():
        raise FileNotFoundError(
            f"Raster not found for Year{year} Plan{plan}: "
            f"{raster_path}"
        )

    with rasterio.open(raster_path) as src:

        raster = src.read(1, masked=True).astype(np.float32)

        depth = np.asarray(raster.filled(0), dtype=np.float32)

        valid = (
            ~np.ma.getmaskarray(raster)
            & np.isfinite(depth)
            & (depth >= 0)
        )

        if src.nodata is not None:
            valid &= depth != src.nodata

    if not np.any(valid):
        raise ValueError(
            f"No valid depth pixels in Year{year} Plan{plan}"
        )

    peak_discharge = float(
        get_field(row, ["peak_discharge"])
    )

    if not np.isfinite(peak_discharge) or peak_discharge < 0:
        raise ValueError(
            f"Invalid peak discharge for Year{year} Plan{plan}"
        )

    return {
        "year": year,
        "plan": plan,
        "depth": depth,
        "valid": valid,
        "peak_discharge": peak_discharge
    }


# --------------------------------------------------
# LOAD TRAINING AND VALIDATION RASTERS
# --------------------------------------------------

print("\nLoading training rasters...")

train_cases = []

for i, key in enumerate(train_keys, start=1):

    train_cases.append(load_case(key))

    if i % 10 == 0:
        print(f"Loaded {i}/{len(train_keys)} training cases")

print("\nLoading validation rasters...")

val_cases = []

for i, key in enumerate(val_keys, start=1):

    val_cases.append(load_case(key))

    print(f"Loaded validation case {i}/{len(val_keys)}")


# --------------------------------------------------
# NORMALIZATION VALUES
# --------------------------------------------------

print("\nCalculating normalization values...")

all_training_depths = np.concatenate([
    case["depth"][case["valid"]]
    for case in train_cases
])

DEPTH_SCALE = float(
    max(np.percentile(all_training_depths, 99), 1.0)
)

del all_training_depths

log_discharge = np.log1p([
    case["peak_discharge"]
    for case in train_cases
])

DISCHARGE_MEAN = float(np.mean(log_discharge))
DISCHARGE_STD = float(np.std(log_discharge))

if DISCHARGE_STD < 1e-8:
    DISCHARGE_STD = 1.0

print(f"Depth scale: {DEPTH_SCALE:.4f} m")
print(f"Discharge mean: {DISCHARGE_MEAN:.6f}")
print(f"Discharge std: {DISCHARGE_STD:.6f}")


# --------------------------------------------------
# DEPTH-STRATIFIED PATCH CANDIDATES
# --------------------------------------------------

print("\nPreparing depth-stratified patch sampling...")

for case in train_cases:

    depth = case["depth"]
    valid = case["valid"]

    case["bin_indices"] = []

    for lower, upper in DEPTH_BINS:

        bin_mask = valid & (depth >= lower) & (depth < upper)

        indices = np.flatnonzero(bin_mask)

        case["bin_indices"].append(indices)

    case["valid_indices"] = np.flatnonzero(valid)


# --------------------------------------------------
# PATCH EXTRACTION
# --------------------------------------------------

def extract_patch(case, center_index):

    depth = case["depth"]
    valid = case["valid"]

    height, width = depth.shape

    center_row, center_col = np.unravel_index(
        center_index,
        (height, width)
    )

    half = PATCH_SIZE // 2

    top = max(0, min(center_row - half, height - PATCH_SIZE))
    left = max(0, min(center_col - half, width - PATCH_SIZE))

    bottom = top + PATCH_SIZE
    right = left + PATCH_SIZE

    depth_patch = depth[top:bottom, left:right]
    valid_patch = valid[top:bottom, left:right]

    if depth_patch.shape != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError("Unexpected patch dimensions.")

    rows = np.arange(top, bottom, dtype=np.float32)
    cols = np.arange(left, right, dtype=np.float32)

    y_grid, x_grid = np.meshgrid(rows, cols, indexing="ij")

    x_grid = (x_grid / max(width - 1, 1)) * 2.0 - 1.0
    y_grid = 1.0 - (y_grid / max(height - 1, 1)) * 2.0

    q = np.log1p(case["peak_discharge"])
    q = (q - DISCHARGE_MEAN) / DISCHARGE_STD

    q_grid = np.full(
        (PATCH_SIZE, PATCH_SIZE),
        q,
        dtype=np.float32
    )

    inputs = np.stack(
        [x_grid, y_grid, q_grid],
        axis=0
    ).astype(np.float32)

    target = (depth_patch / DEPTH_SCALE).astype(np.float32)

    target[~valid_patch] = 0.0

    return (
        torch.from_numpy(inputs),
        torch.from_numpy(target),
        torch.from_numpy(valid_patch.astype(np.float32))
    )


# --------------------------------------------------
# TRAINING PATCH SAMPLING
# --------------------------------------------------

def sample_training_patch(case):

    available_bins = [
        i for i, indices in enumerate(case["bin_indices"])
        if len(indices) > 0
    ]

    if available_bins:

        selected_bin = random.choice(available_bins)

        candidates = case["bin_indices"][selected_bin]

    else:

        candidates = case["valid_indices"]

    center_index = int(random.choice(candidates))

    return extract_patch(case, center_index)


# --------------------------------------------------
# FIXED VALIDATION PATCHES
# --------------------------------------------------

def prepare_validation_patches(case):

    indices = np.flatnonzero(case["valid"])

    number_of_patches = 4

    if len(indices) == 0:
        raise ValueError("Validation case has no valid pixels.")

    positions = np.linspace(
        0,
        len(indices) - 1,
        number_of_patches,
        dtype=np.int64
    )

    selected_indices = indices[positions]

    return [
        extract_patch(case, int(index))
        for index in selected_indices
    ]


print("\nPreparing fixed validation patches...")

validation_patches = [
    prepare_validation_patches(case)
    for case in val_cases
]

print(
    "Validation patches:",
    sum(len(patches) for patches in validation_patches)
)


# --------------------------------------------------
# BUILD DEEPLABV3 MODEL
# --------------------------------------------------

print("\nBuilding DeepLabV3 MobileNetV3 model...")

model = deeplabv3_mobilenet_v3_large(
    weights=None,
    weights_backbone=None,
    num_classes=1
)

replace_batchnorm(model)

model.to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
    min_lr=1e-6
)


# --------------------------------------------------
# FORWARD PASS
# --------------------------------------------------

def predict_depth(inputs):

    output = model(inputs)["out"]

    if output.shape[-2:] != inputs.shape[-2:]:

        output = F.interpolate(
            output,
            size=inputs.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

    return F.relu(output.squeeze(1))


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def evaluate_validation():

    model.eval()

    total_absolute_error = 0.0
    total_squared_error = 0.0
    total_pixels = 0

    with torch.no_grad():

        for case_patches in validation_patches:

            for inputs, target, mask in case_patches:

                inputs = inputs.unsqueeze(0).to(DEVICE)
                target = target.unsqueeze(0).to(DEVICE)
                mask = mask.unsqueeze(0).to(DEVICE)

                prediction = predict_depth(inputs)

                valid_count = mask.sum().item()

                if valid_count == 0:
                    continue

                difference = (
                    prediction - target
                ) * DEPTH_SCALE

                total_absolute_error += (
                    difference.abs() * mask
                ).sum().item()

                total_squared_error += (
                    difference.square() * mask
                ).sum().item()

                total_pixels += int(valid_count)

    if total_pixels == 0:
        raise ValueError("No valid pixels in validation patches.")

    mae = total_absolute_error / total_pixels

    rmse = np.sqrt(
        total_squared_error / total_pixels
    )

    return float(mae), float(rmse)


# --------------------------------------------------
# TRAINING LOSS
# --------------------------------------------------

def calculate_loss(prediction, target, mask):

    absolute_error = torch.abs(
        prediction - target
    )

    masked_error = absolute_error * mask

    denominator = mask.sum().clamp_min(1.0)

    return masked_error.sum() / denominator


# --------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------

print("\n========== STARTING IMPROVED TRAINING ==========")

best_val_mae = float("inf")
best_epoch = 0
bad_epochs = 0

history = []

training_start = time.time()

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.time()

    model.train()

    epoch_loss = 0.0
    updates = 0

    random.shuffle(train_cases)

    for case in train_cases:

        for _ in range(PATCHES_PER_CASE):

            inputs, target, mask = sample_training_patch(case)

            inputs = inputs.unsqueeze(0).to(DEVICE)
            target = target.unsqueeze(0).to(DEVICE)
            mask = mask.unsqueeze(0).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            prediction = predict_depth(inputs)

            loss = calculate_loss(
                prediction,
                target,
                mask
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            epoch_loss += loss.item()
            updates += 1

    train_loss = epoch_loss / max(updates, 1)

    val_mae, val_rmse = evaluate_validation()

    scheduler.step(val_mae)

    current_lr = optimizer.param_groups[0]["lr"]

    epoch_seconds = time.time() - epoch_start

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss={train_loss:.5f} | "
        f"Val MAE={val_mae:.4f} m | "
        f"Val RMSE={val_rmse:.4f} m | "
        f"LR={current_lr:.7f} | "
        f"Time={epoch_seconds:.1f}s"
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_mae_m": val_mae,
        "val_rmse_m": val_rmse,
        "learning_rate": current_lr,
        "seconds": epoch_seconds
    })

    if val_mae < best_val_mae:

        best_val_mae = val_mae
        best_epoch = epoch
        bad_epochs = 0

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "depth_scale": DEPTH_SCALE,
            "discharge_mean": DISCHARGE_MEAN,
            "discharge_std": DISCHARGE_STD,
            "best_epoch": best_epoch,
            "validation_mae_m": best_val_mae,
            "training_version": "improved_v1",
            "input_channels": 3,
            "patch_size": PATCH_SIZE,
            "patches_per_case": PATCHES_PER_CASE,
            "batchnorm": "SafeBatchNorm2d"
        }

        torch.save(
            checkpoint,
            BEST_MODEL_PATH
        )

        print("  Saved new best model.")

    else:

        bad_epochs += 1

    if bad_epochs >= PATIENCE:

        print(
            f"\nEarly stopping: validation MAE did not improve "
            f"for {PATIENCE} consecutive epochs."
        )

        break


# --------------------------------------------------
# SAVE TRAINING HISTORY
# --------------------------------------------------

with HISTORY_PATH.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "epoch",
            "train_loss",
            "val_mae_m",
            "val_rmse_m",
            "learning_rate",
            "seconds"
        ]
    )

    writer.writeheader()
    writer.writerows(history)


# --------------------------------------------------
# TRAINING SUMMARY
# --------------------------------------------------

total_seconds = time.time() - training_start

print("\n========== TRAINING COMPLETE ==========")

print("Best epoch:", best_epoch)
print(f"Best validation MAE: {best_val_mae:.4f} m")
print(f"Total training time: {total_seconds / 60:.2f} minutes")

print("\nImproved model:", BEST_MODEL_PATH)
print("Training history:", HISTORY_PATH)

print("\nTest cases were NOT used during training.")
print("Full-raster test evaluation will be performed separately.")
