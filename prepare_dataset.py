from pathlib import Path
import csv
import math
import sys

PROJECT = Path("Flood_Depth_Prediction")
DISCHARGE_DIR = PROJECT / "dataset/raw/discharge"
DEM_DIR = PROJECT / "dataset/raw/dem"
DEPTH_DIR = PROJECT / "dataset/raw/depth"
OUTPUT = PROJECT / "metadata/dataset.csv"

def number(value):
    value = value.strip().replace(",", "")
    if not value:
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except ValueError:
        return None

records = []
errors = []

for year in range(1, 11):
    csv_path = DISCHARGE_DIR / f"Year{year}.csv"

    if not csv_path.exists():
        errors.append(f"Missing discharge file: {csv_path}")
        continue

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    if len(rows) < 4:
        errors.append(f"Insufficient rows in {csv_path}")
        continue

    # Row 2 contains the ten plan multipliers.
    multiplier_row = rows[1]

    if len(multiplier_row) < 12:
        errors.append(f"Multiplier row has fewer than 12 columns: {csv_path}")
        continue

    for plan in range(1, 11):
        col = plan + 1  # Plan 1 is column index 2.

        multiplier = number(multiplier_row[col])

        if multiplier is None:
            errors.append(f"Invalid multiplier: Year {year}, Plan {plan}")
            continue

        # Read discharge values from Row 4 onward.
        # Timestamps and the original discharge column are ignored.
        discharge_values = []

        for row in rows[3:]:
            if len(row) > col:
                value = number(row[col])
                if value is not None:
                    discharge_values.append(value)

        if not discharge_values:
            errors.append(f"No discharge values: Year {year}, Plan {plan}")
            continue

        peak_discharge = max(discharge_values)

        dem_path = DEM_DIR / f"Year{year}" / f"Plan{plan}_dem.tif"
        depth_path = DEPTH_DIR / f"Year{year}" / f"Plan{plan}_depth.txt"

        if not dem_path.exists():
            errors.append(f"Missing DEM: {dem_path}")
            continue

        if not depth_path.exists():
            errors.append(f"Missing depth file: {depth_path}")
            continue

        records.append({
            "year": year,
            "plan": plan,
            "multiplier": multiplier,
            "peak_discharge": peak_discharge,
            "discharge_csv": str(csv_path).replace("\\", "/"),
            "dem_path": str(dem_path).replace("\\", "/"),
            "depth_path": str(depth_path).replace("\\", "/"),
            "discharge_samples": len(discharge_values)
        })

if errors:
    print("\nERRORS FOUND:")
    for error in errors:
        print("-", error)
    sys.exit("\nDataset CSV was not generated. Fix the listed issues first.")

if len(records) != 100:
    sys.exit(f"Expected 100 cases, but found {len(records)}.")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print("\nSUCCESS!")
print(f"Total simulation cases: {len(records)}")
print(f"Output: {OUTPUT}")
print("\nFirst five records:")

for record in records[:5]:
    print(record)
