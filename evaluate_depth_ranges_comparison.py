from pathlib import Path
import re
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parent

META_FILE = ROOT / "metadata/dataset.csv"
TEST_FILE = ROOT / "splits/test.csv"

MODELS = {
    "Original_U-Net": ROOT / "outputs/unet/full_raster_evaluation/predicted_tif",
    "Improved_U-Net": ROOT / "outputs/unet/full_raster_evaluation_v2/predicted_tif",
}

OUT = ROOT / "outputs/unet/depth_wise_comparison"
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


def find_column(df, candidates):
    for name in candidates:
        if name in df.columns:
            return name
    raise ValueError(f"Missing column. Available: {list(df.columns)}")


def number(value):
    match = re.search(r"\d+", str(value))
    if not match:
        raise ValueError(f"Cannot extract number from {value}")
    return int(match.group())


def resolve_path(value):
    p = Path(str(value).strip().replace("\\", "/"))

    candidates = [p, ROOT / p]

    parts = p.parts
    if parts and parts[0] == "Flood_Depth_Prediction":
        candidates.append(ROOT.joinpath(*parts[1:]))

    candidates.append(ROOT / "metadata" / p)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(f"Cannot find actual raster: {value}")


print("Reading metadata and test split...")

metadata = clean_columns(pd.read_csv(META_FILE))
test = clean_columns(pd.read_csv(TEST_FILE))

yc = find_column(metadata, ["year", "year_id"])
pc = find_column(metadata, ["plan", "plan_id"])
path_col = find_column(
    metadata,
    ["depth_path", "tif_path", "raster_path", "dem_path", "depth_tif", "tif"]
)

ty = find_column(test, ["year", "year_id"])
tp = find_column(test, ["plan", "plan_id"])

test_keys = {
    (number(row[ty]), number(row[tp]))
    for _, row in test.iterrows()
}

metadata["_year"] = metadata[yc].apply(number)
metadata["_plan"] = metadata[pc].apply(number)

records = {
    (int(row["_year"]), int(row["_plan"])): row
    for _, row in metadata.iterrows()
    if (int(row["_year"]), int(row["_plan"])) in test_keys
}

if len(records) != len(test_keys):
    raise RuntimeError("Some test cases are missing from metadata.")

all_case_results = []
all_range_results = []
all_distribution_results = []

for model_name, pred_dir in MODELS.items():
    print(f"\nEvaluating {model_name}...")

    overall = {
        label: {"count": 0, "abs": 0.0, "sq": 0.0}
        for _, _, label in BINS
    }

    distribution = {
        label: {"actual": 0, "predicted": 0}
        for _, _, label in BINS
    }

    for year, plan in sorted(test_keys):
        actual_path = resolve_path(records[(year, plan)][path_col])
        pred_path = pred_dir / f"Year{year}_Plan{plan}_predicted.tif"

        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing prediction: {pred_path}")

        with rasterio.open(actual_path) as src:
            actual = src.read(1).astype(np.float32)
            actual_nodata = src.nodata
            transform = src.transform
            crs = src.crs

        with rasterio.open(pred_path) as src:
            predicted = src.read(1).astype(np.float32)
            pred_nodata = src.nodata

            if src.transform != transform or src.crs != crs:
                raise ValueError(f"Grid/CRS mismatch: Year{year} Plan{plan}")

        if actual.shape != predicted.shape:
            raise ValueError(f"Shape mismatch: Year{year} Plan{plan}")

        valid = np.isfinite(actual) & np.isfinite(predicted)

        if actual_nodata is not None:
            valid &= actual != actual_nodata
        if pred_nodata is not None:
            valid &= predicted != pred_nodata

        valid &= (actual >= 0) & (predicted >= 0)

        a = actual[valid]
        p = predicted[valid]

        if a.size == 0:
            continue

        error = p - a

        for low, high, label in BINS:
            mask = (a >= low) & (a < high)
            count = int(mask.sum())

            if count:
                e = error[mask]
                all_case_results.append({
                    "model": model_name,
                    "year": year,
                    "plan": plan,
                    "actual_depth_range": label,
                    "pixels": count,
                    "MAE_m": float(np.mean(np.abs(e))),
                    "RMSE_m": float(np.sqrt(np.mean(e ** 2))),
                    "Bias_m": float(np.mean(e)),
                })

                overall[label]["count"] += count
                overall[label]["abs"] += float(np.abs(e).sum())
                overall[label]["sq"] += float(np.square(e).sum())

            distribution[label]["actual"] += count
            distribution[label]["predicted"] += int(
                ((p >= low) & (p < high)).sum()
            )

        print(f"Year{year} Plan{plan}: {a.size:,} valid pixels")

    total = sum(x["actual"] for x in distribution.values())

    for _, _, label in BINS:
        item = overall[label]
        count = item["count"]

        all_range_results.append({
            "model": model_name,
            "actual_depth_range": label,
            "pixels": count,
            "MAE_m": item["abs"] / count if count else np.nan,
            "RMSE_m": np.sqrt(item["sq"] / count) if count else np.nan,
        })

        d = distribution[label]
        all_distribution_results.append({
            "model": model_name,
            "depth_range": label,
            "actual_pixels": d["actual"],
            "actual_percent": 100 * d["actual"] / total if total else 0,
            "predicted_pixels": d["predicted"],
            "predicted_percent": 100 * d["predicted"] / total if total else 0,
        })


pd.DataFrame(all_case_results).to_csv(
    OUT / "per_case_depth_metrics_comparison.csv", index=False
)

range_df = pd.DataFrame(all_range_results)
range_df.to_csv(OUT / "depth_range_metrics_comparison.csv", index=False)

pd.DataFrame(all_distribution_results).to_csv(
    OUT / "depth_distribution_comparison.csv", index=False
)

print("\n========== DEPTH-WISE MODEL COMPARISON ==========")
print(range_df.to_string(index=False))

print("\n========== DEPTH DISTRIBUTION COMPARISON ==========")
print(pd.DataFrame(all_distribution_results).to_string(index=False))

print(f"\nAll comparison files saved in: {OUT}")
