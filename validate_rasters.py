from pathlib import Path
import csv
import sys
import numpy as np
import rasterio

PROJECT = Path("Flood_Depth_Prediction")
METADATA = PROJECT / "metadata/dataset.csv"
REPORT = PROJECT / "metadata/raster_validation.csv"

if not METADATA.exists():
    sys.exit("ERROR: metadata/dataset.csv not found.")

results = []

with METADATA.open("r", encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

if len(records) != 100:
    sys.exit(f"Expected 100 dataset records, found {len(records)}.")

for record in records:
    year = record["year"]
    plan = record["plan"]
    dem_path = Path(record["dem_path"])
    depth_path = Path(record["depth_path"])

    result = {
        "year": year,
        "plan": plan,
        "dem_path": str(dem_path),
        "depth_path": str(depth_path),
        "status": "OK",
        "issues": "",
    }

    issues = []

    try:
        with rasterio.open(dem_path) as dem, rasterio.open(depth_path) as depth:

            # Basic raster properties
            result["dem_width"] = dem.width
            result["dem_height"] = dem.height
            result["depth_width"] = depth.width
            result["depth_height"] = depth.height

            result["dem_crs"] = str(dem.crs)
            result["depth_crs"] = str(depth.crs)

            result["dem_pixel_size"] = str(dem.res)
            result["depth_pixel_size"] = str(depth.res)

            result["dem_nodata"] = dem.nodata
            result["depth_nodata"] = depth.nodata

            # Compare dimensions
            if (dem.width, dem.height) != (depth.width, depth.height):
                issues.append("DIMENSION_MISMATCH")

            # Compare coordinate reference systems
            if dem.crs != depth.crs:
                issues.append("CRS_MISMATCH")

            # Compare pixel grid alignment
            if not np.allclose(
                tuple(dem.transform),
                tuple(depth.transform),
                rtol=0,
                atol=1e-7
            ):
                issues.append("TRANSFORM_MISMATCH")

            # Compare spatial bounds
            if not np.allclose(
                tuple(dem.bounds),
                tuple(depth.bounds),
                rtol=0,
                atol=1e-5
            ):
                issues.append("BOUNDS_MISMATCH")

            # Read valid raster values for basic checks
            dem_data = dem.read(1, masked=True)
            depth_data = depth.read(1, masked=True)

            dem_valid = dem_data.compressed()
            depth_valid = depth_data.compressed()

            result["dem_valid_pixels"] = len(dem_valid)
            result["depth_valid_pixels"] = len(depth_valid)

            if len(dem_valid) == 0:
                issues.append("DEM_HAS_NO_VALID_PIXELS")

            if len(depth_valid) == 0:
                issues.append("DEPTH_HAS_NO_VALID_PIXELS")
            else:
                result["depth_min"] = float(np.min(depth_valid))
                result["depth_max"] = float(np.max(depth_valid))
                result["depth_mean"] = float(np.mean(depth_valid))
                result["depth_zero_pixels"] = int(np.count_nonzero(depth_valid == 0))
                result["depth_negative_pixels"] = int(np.count_nonzero(depth_valid < 0))

                if np.any(depth_valid < 0):
                    issues.append("NEGATIVE_DEPTH_VALUES")

            if len(dem_valid) and np.any(~np.isfinite(dem_valid)):
                issues.append("NONFINITE_DEM_VALUES")

            if len(depth_valid) and np.any(~np.isfinite(depth_valid)):
                issues.append("NONFINITE_DEPTH_VALUES")

    except Exception as e:
        issues.append("READ_ERROR: " + str(e))

    if issues:
        result["status"] = "CHECK"
        result["issues"] = "; ".join(issues)

    results.append(result)

# Save report
fieldnames = sorted(set().union(*(r.keys() for r in results)))

with REPORT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

passed = sum(r["status"] == "OK" for r in results)
failed = len(results) - passed

print("\n========== RASTER VALIDATION ==========")
print("Total pairs:", len(results))
print("Passed:", passed)
print("Need checking:", failed)
print("Report:", REPORT)

if failed:
    print("\nPairs requiring attention:")
    for r in results:
        if r["status"] != "OK":
            print(
                f"Year {r['year']} Plan {r['plan']}: "
                f"{r['issues']}"
            )
else:
    print("\nAll 100 DEM-depth pairs passed the checks.")

print("\nFirst five pairs:")
for r in results[:5]:
    print(
        f"Year {r['year']} Plan {r['plan']}: "
        f"{r['status']} | "
        f"Depth range: {r.get('depth_min', 'N/A')} to "
        f"{r.get('depth_max', 'N/A')}"
    )
