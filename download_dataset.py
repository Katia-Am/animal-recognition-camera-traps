"""
Download the 5,000 selected Caltech Camera Traps (CCT) images.

Run from the root of the cloned project:
    python download_dataset.py

Expected metadata:
    data/metadata/cct_selected_5000_metadata.csv

Images are saved to:
    data/raw/images/

The script resumes safely: valid JPEGs already present are skipped.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
import sys
import time

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parent
METADATA_PATH = PROJECT_DIR / "data" / "metadata" / "cct_selected_5000_metadata.csv"
IMAGE_DIR = PROJECT_DIR / "data" / "raw" / "images"

BASE_URL = (
    "https://storage.googleapis.com/public-datasets-lila/"
    "caltech-unzipped/cct_images/"
)

MAX_WORKERS = 8
MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 60


def is_valid_jpeg(path: Path) -> bool:
    """Return True only if the file can be verified as a JPEG."""
    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                return False
            image.verify()
        return True
    except Exception:
        return False


def download_one(filename: str):
    destination = IMAGE_DIR / filename
    temporary = IMAGE_DIR / (filename + ".part")

    if destination.exists():
        if is_valid_jpeg(destination):
            return "already_exists", filename
        destination.unlink()

    url = BASE_URL + filename

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(url, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()

            # Verify the downloaded bytes before saving them.
            with Image.open(BytesIO(response.content)) as image:
                if image.format != "JPEG":
                    raise ValueError(f"Unexpected image format: {image.format}")
                image.verify()

            temporary.write_bytes(response.content)
            temporary.replace(destination)
            return "downloaded", filename

        except Exception as error:
            if temporary.exists():
                temporary.unlink()

            if attempt < MAX_ATTEMPTS:
                time.sleep(attempt)

            else:
                return "failed", f"{filename}: {error}"

    return "failed", filename


def main():
    if not METADATA_PATH.exists():
        print("ERROR: Metadata CSV not found:")
        print(METADATA_PATH)
        print("\nMake sure you run this script from the cloned project folder,")
        print("and that data/metadata/cct_selected_5000_metadata.csv is present.")
        sys.exit(1)

    metadata = pd.read_csv(METADATA_PATH)

    if "file_name" not in metadata.columns:
        print("ERROR: The CSV must contain a 'file_name' column.")
        print("Columns found:", list(metadata.columns))
        sys.exit(1)

    filenames = metadata["file_name"].dropna().astype(str).drop_duplicates().tolist()

    if len(filenames) != 5000:
        print(f"WARNING: Expected 5,000 unique filenames; found {len(filenames)}.")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Project folder: {PROJECT_DIR}")
    print(f"Images to retrieve: {len(filenames)}")
    print(f"Destination: {IMAGE_DIR}")
    print("Starting download. Existing valid JPEGs will be skipped.\n")

    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(download_one, name) for name in filenames]
        for future in tqdm(as_completed(futures), total=len(futures), desc="CCT images"):
            results.append(future.result())

    downloaded = sum(status == "downloaded" for status, _ in results)
    already_exists = sum(status == "already_exists" for status, _ in results)
    failed = [detail for status, detail in results if status == "failed"]

    print("\nDOWNLOAD SUMMARY")
    print("Newly downloaded:", downloaded)
    print("Already present and valid:", already_exists)
    print("Failed:", len(failed))
    print("Total selected:", len(filenames))

    # Final verification of all requested files.
    valid_count = sum(is_valid_jpeg(IMAGE_DIR / name) for name in filenames)
    missing_or_invalid = [
        name for name in filenames if not is_valid_jpeg(IMAGE_DIR / name)
    ]

    print("\nFINAL VERIFICATION")
    print("Valid JPEG images:", valid_count)
    print("Missing or invalid:", len(missing_or_invalid))

    if failed:
        print("\nSome downloads failed:")
        for item in failed[:20]:
            print("-", item)

    if missing_or_invalid:
        print("\nMissing/invalid filenames (first 20):")
        for item in missing_or_invalid[:20]:
            print("-", item)
        print("\nYou can run the same command again; valid files will be skipped.")
        sys.exit(1)

    print("\nSUCCESS: All selected images are present and valid.")


if __name__ == "__main__":
    main()
