
from pathlib import Path
import csv
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torch.nn import BatchNorm2d

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT / "outputs/models/deeplabv3_depth_improved.pth"
METADATA_PATH = PROJECT / "metadata/dataset.csv"
VAL_SPLIT_PATH = PROJECT / "splits/val.csv"

PATCH_SIZE = 256
DEVICE = torch.device("cpu")

torch.set_num_threads(4)

# --------------------------------------------------
# LOAD CHECKPOINT
# --------------------------------------------------

print("Loading checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = deeplabv3_mobilenet_v3_large(
    weights=None,
    weights_backbone=None,
    num_classes=1
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

DEPTH_SCALE = float(checkpoint["depth_scale"])
DISCHARGE_MEAN = float(checkpoint["discharge_mean"])
DISCHARGE_STD = float(checkpoint["discharge_std"])

print("Best epoch:", checkpoint["best_epoch"])
print("Depth scale:", DEPTH_SCALE)

# --------------------------------------------------
# READ VALIDATION CASE
# --------------------------------------------------

with open(VAL_SPLIT_PATH, newline="") as f:
    val_rows = list(csv.DictReader(f))

with open(METADATA_PATH, newline="") as f:
    metadata_rows = list(csv.DictReader(f))

metadata = {
    (int(row["year"]), int(row["plan"])): row
    for row in metadata_rows
}

first_case = val_rows[0]
year = int(first_case["year"])
plan = int(first_case["plan"])

record = metadata[(year, plan)]

tif_path = Path(record["dem_path"])

if not tif_path.is_absolute():
    parts = tif_path.parts
    if parts and parts[0] == PROJECT.name:
        tif_path = PROJECT.joinpath(*parts[1:])
    else:
        tif_path = PROJECT / tif_path

print("\nValidation case:", f"Year{year} Plan{plan}")
print("Raster:", tif_path)

with rasterio.open(tif_path) as src:
    depth = src.read(1).astype(np.float32)
    nodata = src.nodata

valid = np.isfinite(depth)

if nodata is not None:
    valid &= depth != nodata

valid &= depth >= 0

if not valid.any():
    raise ValueError("No valid pixels in validation raster.")

# --------------------------------------------------
# BUILD INPUT PATCH
# --------------------------------------------------

height, width = depth.shape
valid_indices = np.flatnonzero(valid)

# Select a valid pixel near the middle of the valid-index list.
center_index = int(valid_indices[len(valid_indices) // 2])
center_row, center_col = np.unravel_index(
    center_index, depth.shape
)

half = PATCH_SIZE // 2

top = max(0, min(center_row - half, height - PATCH_SIZE))
left = max(0, min(center_col - half, width - PATCH_SIZE))

bottom = top + PATCH_SIZE
right = left + PATCH_SIZE

if height < PATCH_SIZE or width < PATCH_SIZE:
    raise ValueError("Raster is smaller than the required patch size.")

rows = np.arange(top, bottom, dtype=np.float32)
cols = np.arange(left, right, dtype=np.float32)

y_grid, x_grid = np.meshgrid(rows, cols, indexing="ij")

x_grid = (x_grid / max(width - 1, 1)) * 2.0 - 1.0
y_grid = 1.0 - (y_grid / max(height - 1, 1)) * 2.0

q_raw = float(record["peak_discharge"])
q_log = np.log1p(q_raw)
q_normalized = (q_log - DISCHARGE_MEAN) / DISCHARGE_STD

q_grid = np.full(
    (PATCH_SIZE, PATCH_SIZE),
    q_normalized,
    dtype=np.float32
)

base_input = np.stack(
    [x_grid, y_grid, q_grid],
    axis=0
).astype(np.float32)

# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict(inputs):
    tensor = torch.from_numpy(
        inputs.astype(np.float32)
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)["out"]

        if output.shape[-2:] != tensor.shape[-2:]:
            output = F.interpolate(
                output,
                size=tensor.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        prediction = F.relu(output.squeeze(1))

    return prediction.squeeze(0).cpu().numpy() * DEPTH_SCALE


def report(name, values):
    values = values[np.isfinite(values)]

    print(f"\n{name}")
    print("-" * 45)
    print("Minimum:", round(float(values.min()), 5), "m")
    print("Maximum:", round(float(values.max()), 5), "m")
    print("Mean:", round(float(values.mean()), 5), "m")
    print("Std:", round(float(values.std()), 5), "m")
    print("10th percentile:", round(float(np.percentile(values, 10)), 5))
    print("50th percentile:", round(float(np.percentile(values, 50)), 5))
    print("90th percentile:", round(float(np.percentile(values, 90)), 5))
    print("Unique values (3 decimals):", np.unique(np.round(values, 3)).size)


# --------------------------------------------------
# TEST 1: NORMAL INPUT
# --------------------------------------------------

print("\nRunning input sensitivity tests...")

normal_prediction = predict(base_input)
report("NORMAL INPUT", normal_prediction)

# --------------------------------------------------
# TEST 2: CHANGE DISCHARGE INPUT
# --------------------------------------------------

low_q_input = base_input.copy()
high_q_input = base_input.copy()

low_q_input[2, :, :] -= 1.0
high_q_input[2, :, :] += 1.0

low_q_prediction = predict(low_q_input)
high_q_prediction = predict(high_q_input)

report("LOWER DISCHARGE INPUT", low_q_prediction)
report("HIGHER DISCHARGE INPUT", high_q_prediction)

print("\nDischarge sensitivity:")
print(
    "Mean absolute prediction change:",
    round(float(np.mean(np.abs(
        high_q_prediction - low_q_prediction
    ))), 6), "m"
)
print(
    "Mean signed prediction change:",
    round(float(np.mean(
        high_q_prediction - low_q_prediction
    )), 6), "m"
)

# --------------------------------------------------
# TEST 3: CHANGE COORDINATE INPUTS
# --------------------------------------------------

changed_coordinates = base_input.copy()

changed_coordinates[0, :, :] = -changed_coordinates[0, :, :]
changed_coordinates[1, :, :] = -changed_coordinates[1, :, :]

coordinate_prediction = predict(changed_coordinates)

report("CHANGED COORDINATES", coordinate_prediction)

print("\nCoordinate sensitivity:")
print(
    "Mean absolute prediction change:",
    round(float(np.mean(np.abs(
        coordinate_prediction - normal_prediction
    ))), 6), "m"
)

# --------------------------------------------------
# REFERENCE DEPTH DISTRIBUTION
# --------------------------------------------------

reference_patch = depth[top:bottom, left:right]
reference_mask = valid[top:bottom, left:right]

report(
    "ACTUAL HEC-RAS DEPTH IN PATCH",
    reference_patch[reference_mask]
)

print("\nDIAGNOSTIC COMPLETE")
 

