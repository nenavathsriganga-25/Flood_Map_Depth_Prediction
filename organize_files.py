from pathlib import Path
import shutil
import sys

ROOT = Path.cwd()
DEST = ROOT / "Flood_Depth_Prediction"

if DEST.exists():
    print("ERROR: Destination folder already exists.")
    print("No files were changed. Check the folder first.")
    sys.exit(1)

cases = []
errors = []

# Validate all 100 plan folders.
for year in range(1, 11):
    for plan in range(1, 11):
        folder = ROOT / f"Year{year}" / f"plan{plan}"

        if not folder.is_dir():
            errors.append(f"Missing: {folder}")
            continue

        tifs = [
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
        ]

        txts = [
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() == ".txt"
        ]

        if len(tifs) != 1:
            errors.append(f"{folder}: found {len(tifs)} TIFF files")
        if len(txts) != 1:
            errors.append(f"{folder}: found {len(txts)} TXT files")

        if len(tifs) == 1 and len(txts) == 1:
            cases.append((year, plan, tifs[0], txts[0]))

if errors:
    print("Please fix these issues first:")
    for error in errors:
        print("-", error)
    sys.exit(1)

# Create project structure.
folders = [
    "dataset/raw/dem",
    "dataset/raw/depth",
    "dataset/raw/discharge",
    "dataset/raw/images",
    "dataset/processed",
    "metadata",
    "splits",
    "src",
    "outputs/models",
    "outputs/predicted_maps",
    "outputs/comparison_maps",
    "outputs/metrics",
]

for folder in folders:
    (DEST / folder).mkdir(parents=True, exist_ok=True)

# Copy DEM, depth TXT and available images.
for year, plan, tif, txt in cases:
    dem_dir = DEST / "dataset/raw/dem" / f"Year{year}"
    depth_dir = DEST / "dataset/raw/depth" / f"Year{year}"
    image_dir = DEST / "dataset/raw/images" / f"Year{year}"

    dem_dir.mkdir(exist_ok=True)
    depth_dir.mkdir(exist_ok=True)

    shutil.copy2(tif, dem_dir / f"Plan{plan}_dem{tif.suffix.lower()}")
    shutil.copy2(txt, depth_dir / f"Plan{plan}_depth.txt")

    images = [
        p for p in (ROOT / f"Year{year}" / f"plan{plan}").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}
    ]

    for i, img in enumerate(images, 1):
        image_dir.mkdir(exist_ok=True)
        suffix = f"_{i}" if len(images) > 1 else ""
        shutil.copy2(
            img,
            image_dir / f"Plan{plan}{suffix}{img.suffix.lower()}"
        )

print("\nSUCCESS!")
print("DEM files copied:", len(cases))
print("Depth files copied:", len(cases))
print("Folder structure created:", DEST)
print("Original files were not moved or deleted.")
print("Excel files will be added separately.")
