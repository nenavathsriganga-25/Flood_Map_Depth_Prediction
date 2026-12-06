from pathlib import Path
from zipfile import ZipFile
import re
import shutil
import sys

home = Path.home()
project = home / "Desktop/OELP/Main_folder/Flood_Depth_Prediction"
destination = project / "dataset/raw/discharge"

if not project.is_dir():
    sys.exit("Project folder not found.")

archives = []
for base in [home / "Desktop", home / "Downloads"]:
    if base.exists():
        archives.extend(
            p for p in base.rglob("All_years_excel_data*.zip")
            if p.is_file()
        )

archives = list(set(archives))

if len(archives) != 1:
    print("Expected exactly one matching ZIP file.")
    print("Found:", len(archives))
    for p in archives:
        print(p)
    sys.exit("Please keep one ZIP on Desktop or Downloads.")

archive = archives[0]
found = {}

with ZipFile(archive) as z:
    for name in z.namelist():
        if not name.lower().endswith(".csv"):
            continue
        if "__MACOSX" in name or ".ipynb_checkpoints" in name:
            continue

        match = re.search(r"year\s*(\d+)", Path(name).stem, re.I)
        if not match:
            continue

        year = int(match.group(1))
        if year in found:
            sys.exit(f"Duplicate CSV found for Year {year}")

        found[year] = z.read(name)

if set(found) != set(range(1, 11)):
    sys.exit(f"Expected Year 1 to Year 10 CSVs. Found: {sorted(found)}")

destination.mkdir(parents=True, exist_ok=True)

for year, content in sorted(found.items()):
    output = destination / f"Year{year}.csv"
    output.write_bytes(content)
    print("Copied:", output.name)

print("\nSUCCESS: All 10 yearly discharge CSV files added.")
print("ZIP source:", archive)
