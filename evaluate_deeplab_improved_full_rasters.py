from pathlib import Path
import csv
import numpy as np
import rasterio
import torch
import matplotlib.pyplot as plt

from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT / "outputs/models/deeplabv3_depth_improved.pth"
METADATA_PATH = PROJECT / "metadata/dataset.csv"
TEST_SPLIT_PATH = PROJECT / "splits/test.csv"

OUTPUT_DIR = PROJECT / "outputs/full_raster_evaluation_improved"
PRED_DIR = OUTPUT_DIR / "predicted_tif"
IMAGE_DIR = OUTPUT_DIR / "comparison_images"

PRED_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

PATCH = 256
STRIDE = 192
DEVICE = torch.device("cpu")

torch.set_num_threads(8)

# --------------------------------------------------
# LOAD CHECKPOINT
# --------------------------------------------------

print("Loading trained model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

DEPTH_SCALE = float(checkpoint["depth_scale"])
Q_MEAN = float(checkpoint["discharge_mean"])
Q_STD = float(checkpoint["discharge_std"])

model = deeplabv3_mobilenet_v3_large(
    weights=None,
    weights_backbone=None,
    num_classes=1
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Best training epoch:", checkpoint["best_epoch"])
print("Depth scale:", DEPTH_SCALE)

# --------------------------------------------------
# LOAD TEST CASES
# --------------------------------------------------

with METADATA_PATH.open(encoding="utf-8-sig", newline="") as f:
    metadata = list(csv.DictReader(f))

metadata_map = {
    (int(r["year"]), int(r["plan"])): r
    for r in metadata
}

with TEST_SPLIT_PATH.open(encoding="utf-8-sig", newline="") as f:
    test_rows = list(csv.DictReader(f))

test_records = []

for row in test_rows:
    key = (int(row["year"]), int(row["plan"]))

    if key not in metadata_map:
        raise ValueError(f"Missing metadata for {key}")

    test_records.append(metadata_map[key])

print("\nTest cases:", len(test_records))

# --------------------------------------------------
# TILE START POSITIONS
# --------------------------------------------------

def tile_positions(length):
    if length < PATCH:
        raise ValueError("Raster dimension is smaller than patch size.")

    positions = list(range(0, length - PATCH + 1, STRIDE))
    last = length - PATCH

    if positions[-1] != last:
        positions.append(last)

    return positions

# --------------------------------------------------
# FULL RASTER PREDICTION
# --------------------------------------------------

def predict_full_raster(depth_shape, discharge):
    height, width = depth_shape

    y_positions = tile_positions(height)
    x_positions = tile_positions(width)

    prediction_sum = np.zeros(
        (height, width), dtype=np.float32
    )
    prediction_count = np.zeros(
        (height, width), dtype=np.uint16
    )

    q = (np.log1p(discharge) - Q_MEAN) / Q_STD

    with torch.inference_mode():
        for yi, y0 in enumerate(y_positions):
            for xi, x0 in enumerate(x_positions):

                y1 = y0 + PATCH
                x1 = x0 + PATCH

                rows = np.arange(y0, y1, dtype=np.float32)
                cols = np.arange(x0, x1, dtype=np.float32)

                x_channel = np.broadcast_to(
                    (2.0 * cols / (width - 1) - 1.0)[None, :],
                    (PATCH, PATCH)
                )

                y_channel = np.broadcast_to(
                    (1.0 - 2.0 * rows / (height - 1))[:, None],
                    (PATCH, PATCH)
                )

                q_channel = np.full(
                    (PATCH, PATCH), q, dtype=np.float32
                )

                inputs = np.stack([
                    x_channel,
                    y_channel,
                    q_channel
                ]).astype(np.float32)

                inputs = torch.from_numpy(inputs)
                inputs = inputs.unsqueeze(0).to(DEVICE)

                output = model(inputs)["out"]
                output = output.clamp_min(0)

                pred_patch = (
                    output[0, 0].cpu().numpy() * DEPTH_SCALE
                )

                prediction_sum[y0:y1, x0:x1] += pred_patch
                prediction_count[y0:y1, x0:x1] += 1

            print(
                f"    Completed tile row {yi + 1}/{len(y_positions)}",
                end="\r"
            )

    prediction = prediction_sum / np.maximum(
        prediction_count, 1
    )

    print()
    return prediction

# --------------------------------------------------
# METRICS AND OUTPUT
# --------------------------------------------------

case_results = []

total_absolute_error = 0.0
total_squared_error = 0.0
total_actual_sum = 0.0
total_actual_squared_sum = 0.0
total_pixels = 0

print("\n========== FULL-RASTER TEST EVALUATION ==========")

for index, record in enumerate(test_records, 1):

    year = int(record["year"])
    plan = int(record["plan"])
    discharge = float(record["peak_discharge"])

    key = (year, plan)

    tif_path = Path(record["dem_path"])

    if not tif_path.is_absolute():
    	parts = tif_path.parts

    	if parts and parts[0] == PROJECT.name:
        	tif_path = PROJECT.joinpath(*parts[1:])
    	else:
        	tif_path = PROJECT / tif_path
    print(
        f"\n[{index}/{len(test_records)}] "
        f"Year {year} Plan {plan}"
    )

    with rasterio.open(tif_path) as src:
        masked = src.read(1, masked=True)
        actual = np.asarray(
            masked.filled(0), dtype=np.float32
        )
        valid = (
            ~np.ma.getmaskarray(masked)
            & np.isfinite(actual)
            & (actual >= 0)
        )
        profile = src.profile.copy()

    predicted = predict_full_raster(
        actual.shape, discharge
    )

    # Evaluate only the original valid HEC-RAS pixels.
    error = predicted[valid] - actual[valid]

    pixels = int(valid.sum())
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))

    total_absolute_error += float(np.abs(error).sum())
    total_squared_error += float(np.square(error).sum())
    total_actual_sum += float(actual[valid].sum())
    total_actual_squared_sum += float(
        np.square(actual[valid]).sum()
    )
    total_pixels += pixels

    case_results.append({
        "year": year,
        "plan": plan,
        "valid_pixels": pixels,
        "MAE_m": mae,
        "RMSE_m": rmse
    })

    print(f"  Valid pixels: {pixels:,}")
    print(f"  MAE:  {mae:.4f} m")
    print(f"  RMSE: {rmse:.4f} m")

    # Save predicted depth GeoTIFF.
    nodata = profile.get("nodata")
    if nodata is None:
        nodata = -9999.0

    output_array = np.where(
        valid, predicted, nodata
    ).astype(np.float32)

    output_profile = profile.copy()
    output_profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=nodata,
        compress="deflate"
    )

    pred_path = PRED_DIR / f"Year{year}_Plan{plan}_predicted.tif"

    with rasterio.open(pred_path, "w", **output_profile) as dst:
        dst.write(output_array, 1)
        dst.set_band_description(1, "Predicted flood depth (m)")

    # Save actual vs predicted comparison image.
    actual_masked = np.ma.masked_where(~valid, actual)
    predicted_masked = np.ma.masked_where(~valid, predicted)

    difference = np.ma.masked_where(
        ~valid, predicted - actual
    )

    depth_max = float(np.percentile(actual[valid], 99))
    diff_max = max(
        float(np.percentile(np.abs(error), 99)), 0.1
    )

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    panels = [
        (actual_masked, "Actual HEC-RAS depth", "Blues", 0, depth_max),
        (predicted_masked, "Predicted depth", "Blues", 0, depth_max),
        (difference, "Prediction error (m)", "RdBu_r", -diff_max, diff_max)
    ]

    for ax, (data, title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(
            data,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax
        )
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Year {year} Plan {plan} | "
        f"MAE={mae:.3f} m | RMSE={rmse:.3f} m"
    )

    fig.tight_layout()

    image_path = IMAGE_DIR / f"Year{year}_Plan{plan}_comparison.png"
    fig.savefig(image_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

# --------------------------------------------------
# OVERALL METRICS
# --------------------------------------------------

overall_mae = total_absolute_error / total_pixels
overall_rmse = np.sqrt(total_squared_error / total_pixels)

actual_mean = total_actual_sum / total_pixels

total_variance = (
    total_actual_squared_sum
    - total_pixels * actual_mean ** 2
)

overall_r2 = (
    1.0 - total_squared_error / total_variance
    if total_variance > 0 else float("nan")
)

# --------------------------------------------------
# SAVE CSV RESULTS
# --------------------------------------------------

case_csv = OUTPUT_DIR / "per_case_metrics.csv"

with case_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "year", "plan", "valid_pixels", "MAE_m", "RMSE_m"
        ]
    )
    writer.writeheader()
    writer.writerows(case_results)

summary_csv = OUTPUT_DIR / "overall_metrics.csv"

with summary_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Metric", "Value"])
    writer.writerow(["Test cases", len(test_records)])
    writer.writerow(["Valid pixels", total_pixels])
    writer.writerow(["Full-raster MAE (m)", overall_mae])
    writer.writerow(["Full-raster RMSE (m)", overall_rmse])
    writer.writerow(["Full-raster R2", overall_r2])

print("\n========== FINAL FULL-RASTER RESULTS ==========")
print("Test cases:", len(test_records))
print("Total valid pixels:", f"{total_pixels:,}")
print(f"Full-raster MAE:  {overall_mae:.4f} m")
print(f"Full-raster RMSE: {overall_rmse:.4f} m")
print(f"Full-raster R2:   {overall_r2:.4f}")

print("\nSaved outputs:")
print("Predicted TIFFs:", PRED_DIR)
print("Comparison images:", IMAGE_DIR)
print("Per-case metrics:", case_csv)
print("Overall metrics:", summary_csv)

print("\nFULL-RASTER EVALUATION COMPLETE")
