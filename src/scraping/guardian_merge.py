import csv
import glob
import os
import sys

# Fix: increase CSV field size limit to handle long bodyText fields
csv.field_size_limit(sys.maxsize)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
BASE_DIR = "."
OUT_CSV  = "guardian_2019_2025_MERGED.csv"

# Only include the final yearly CSVs (2019-2025), skip old test files
ALLOWED_FILES = {
    "guardian_2019.csv",
    "guardian_2020.csv",
    "guardian_2021.csv",
    "guardian_2022.csv",
    "guardian_2023.csv",
    "guardian_2024_F.csv",
    "guardian_2025.csv",
}

FIELDNAMES = [
    "id", "type", "sectionId", "sectionName",
    "webPublicationDate", "webTitle", "webUrl",
    "headline", "byline", "wordcount", "trailText",
    "bodyText", "thumbnail"
]


def find_csv_files(base_dir: str) -> list:
    pattern = os.path.join(base_dir, "**", "guardian_*.csv")
    files = glob.glob(pattern, recursive=True)
    # Only keep the final yearly files, skip MERGED and test files
    files = [f for f in files if os.path.basename(f) in ALLOWED_FILES]
    files.sort()
    return files


def merge_csvs(files: list, out_csv: str):
    print(f"\n{'='*55}")
    print(f"  MERGING {len(files)} CSV FILES")
    print(f"{'='*55}")

    all_rows = []
    seen_ids = set()

    for filepath in files:
        filename = os.path.basename(filepath)
        count_before = len(all_rows)

        with open(filepath, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                aid = row.get("id", "").strip()
                if not aid or aid in seen_ids:
                    continue
                normalized = {field: row.get(field, "") for field in FIELDNAMES}
                all_rows.append(normalized)
                seen_ids.add(aid)

        added = len(all_rows) - count_before
        print(f"  {filename:<35} → +{added:>5} articles")

    print(f"\n  Total before sort : {len(all_rows)} articles")

    # Sort by date (ISO format sorts correctly as string)
    all_rows.sort(key=lambda x: x.get("webPublicationDate", ""))

    print(f"  Sorting by date   : ✅")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n{'='*55}")
    print(f"  ✅ DONE")
    print(f"  Total articles    : {len(all_rows)}")
    print(f"  Date range        : {all_rows[0]['webPublicationDate'][:10]}  →  {all_rows[-1]['webPublicationDate'][:10]}")
    print(f"  Output file       : {out_csv}")
    print(f"{'='*55}\n")


def main():
    files = find_csv_files(BASE_DIR)

    if not files:
        print("❌ No CSV files found. Make sure you run this from inside z_FINAL.")
        return

    print("\nFiles to merge:")
    for f in files:
        print(f"  {f}")

    merge_csvs(files, OUT_CSV)


if __name__ == "__main__":
    main()