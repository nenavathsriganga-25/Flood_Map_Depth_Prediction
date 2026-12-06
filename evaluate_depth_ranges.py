import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path.cwd()
PROJECT = ROOT / "Flood_Depth_Prediction"
EVAL = PROJECT / "outputs/unet/full_raster_evaluation"
PRED_DIR = EVAL / "predicted_tif"
META_FILE = PROJECT / "metadata/dataset.csv"
TEST_FILE = PROJECT / "splits/test.csv"

OUT = PROJECT / "outputs/unet/depth_wise_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

BINS = [
    (0.0, 0.5, "0-0.5m"),
    (0.5, 1.0, "0.5-1m"),
    (1.0, 2.0, "1-2m"),
    (2.0, 3.0, "2-3m"),
    (3.0, 5.0, "3-5m"),
    (5.0, np.inf, "Above 5m"),
]


def clean_columns(df):
    df = df.copy()
    df.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_")
        for c in df.columns
    ]
    return df


def find_column(df, candidates, description):
    for name in candidates:
        if name in df.columns:
            return name
    raise ValueError(
        f"Cannot find {description}. Available columns: {list(df.columns)}"
    )


def number(value):
    match = re.search(r"\d+", str(value))
    if not match:
        raise ValueError(f"Cannot extract number from: {value}")
    return int(match.group())


def get_case_keys(df):
    df = clean_columns(df)
    yc = find_column(df, ["year", "year_id"], "year column")
    pc = find_column(df, ["plan", "plan_id"], "plan column")
    return {
        (number(row[yc]), number(row[pc]))
        for _, row in df.iterrows()
    }


def resolve_path(value):
    p = Path(str(value).strip().replace("\\", "/"))
    candidates = [
        p,
        ROOT / p,
        PROJECT / p,
        META_FILE.parent / p,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Cannot find raster: {value}\nChecked: {candidates}"
    )


def get_actual_path(row, path_col):
    return resolve_path(row[path_col])


print("Reading metadata and test split...")

metadata = clean_columns(pd.read_csv(META_FILE))
test = pd.read_csv(TEST_FILE)

year_col = find_column(metadata, ["year", "year_id"], "metadata year")
plan_col = find_column(metadata, ["plan", "plan_id"], "metadata plan")
path_col = find_column(
    metadata,
    ["depth_path", "tif_path", "raster_path",
     "dem_path", "depth_tif", "tif"],
    "actual depth TIFF path"
)

test_keys = get_case_keys(test)

metadata["_year"] = metadata[year_col].apply(number)
metadata["_plan"] = metadata[plan_col].apply(number)

metadata = metadata[
    metadata.apply(
        lambda r: (r["_year"], r["_plan"]) in test_keys,
        axis=1
    )
]

records = {}
for _, row in metadata.iterrows():
    key = (int(row["_year"]), int(row["_plan"]))
    records[key] = row

if len(records) != len(test_keys):
    missing = sorted(test_keys - set(records))
    raise RuntimeError(f"Missing metadata records for: {missing}")

print(f"Found {len(records)} test cases.")
print("Starting depth-wise evaluation...\n")

case_results = []
overall = {
    label: {"count": 0, "abs": 0.0, "sq": 0.0}
    for _, _, label in BINS
}
distribution = {
    label: {"actual": 0, "predicted": 0}
    for _, _, label in BINS
}

for year, plan in sorted(test_keys):
    actual_path = get_actual_path(records[(year, plan)], path_col)
    pred_path = PRED_DIR / f"Year{year}_Plan{plan}_predicted.tif"

    if not pred_path.is_file():
        raise FileNotFoundError(f"Prediction not found: {pred_path}")

    with rasterio.open(actual_path) as src:
        actual = src.read(1).astype(np.float32)
        actual_nodata = src.nodata
        actual_transform = src.transform
        actual_crs = src.crs

    with rasterio.open(pred_path) as src:
        predicted = src.read(1).astype(np.float32)
        pred_nodata = src.nodata
        pred_transform = src.transform
        pred_crs = src.crs

    if actual.shape != predicted.shape:
        raise ValueError(
            f"Shape mismatch for Year{year} Plan{plan}: "
            f"{actual.shape} vs {predicted.shape}"
        )

    if actual_transform != pred_transform or actual_crs != pred_crs:
        raise ValueError(
            f"Grid/CRS mismatch for Year{year} Plan{plan}"
        )

    valid = np.isfinite(actual) & np.isfinite(predicted)

    if actual_nodata is not None:
        valid &= actual != actual_nodata
    if pred_nodata is not None:
        valid &= predicted != pred_nodata

    valid &= actual >= 0
    valid &= predicted >= 0

    actual_v = actual[valid]
    pred_v = predicted[valid]

    if actual_v.size == 0:
        print(f"Skipping Year{year} Plan{plan}: no valid pixels")
        continue

    error = pred_v - actual_v

    for low, high, label in BINS:
        mask = (actual_v >= low) & (actual_v < high)
        count = int(mask.sum())

        if count == 0:
            continue

        e = error[mask]
        mae = float(np.mean(np.abs(e)))
        rmse = float(np.sqrt(np.mean(e ** 2)))

        case_results.append({
            "year": year,
            "plan": plan,
            "actual_depth_range": label,
            "pixels": count,
            "MAE_m": mae,
            "RMSE_m": rmse,
            "Bias_m": float(np.mean(e)),
        })

        overall[label]["count"] += count
        overall[label]["abs"] += float(np.abs(e).sum())
        overall[label]["sq"] += float(np.square(e).sum())

        distribution[label]["actual"] += count

    for low, high, label in BINS:
        distribution[label]["predicted"] += int(
            ((pred_v >= low) & (pred_v < high)).sum()
        )

    print(
        f"Year{year} Plan{plan}: "
        f"{actual_v.size:,} valid pixels evaluated"
    )

case_df = pd.DataFrame(case_results)
case_df.to_csv(OUT / "per_case_depth_metrics.csv", index=False)

overall_rows = []
for _, _, label in BINS:
    item = overall[label]
    count = item["count"]

    overall_rows.append({
        "actual_depth_range": label,
        "pixels": count,
        "MAE_m": item["abs"] / count if count else np.nan,
        "RMSE_m": np.sqrt(item["sq"] / count) if count else np.nan,
    })

pd.DataFrame(overall_rows).to_csv(
    OUT / "depth_range_metrics.csv", index=False
)

total = sum(x["actual"] for x in distribution.values())
distribution_rows = []

for _, _, label in BINS:
    a = distribution[label]["actual"]
    p = distribution[label]["predicted"]

    distribution_rows.append({
        "depth_range": label,
        "actual_pixels": a,
        "actual_percent": 100 * a / total if total else 0,
        "predicted_pixels": p,
        "predicted_percent": 100 * p / total if total else 0,
    })

pd.DataFrame(distribution_rows).to_csv(
    OUT / "depth_distribution.csv", index=False
)

print("\n========== DEPTH-WISE RESULTS ==========")
print(pd.DataFrame(overall_rows).to_string(index=False))

print("\n========== DEPTH DISTRIBUTION ==========")
print(pd.DataFrame(distribution_rows).to_string(index=False))

print(f"\nAll results saved in: {OUT}")
