from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.feature import hog
from tqdm import tqdm


# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = ROOT / "data/metadata/cct_selected_5000_metadata.csv"
IMAGE_DIR = ROOT / "data/raw/images"
OUTPUT_PATH = ROOT / "results/features/hog_features.npz"

IMAGE_SIZE = (128, 128)

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys"
}


# =====================================
# IMAGE PREPROCESSING
# =====================================

def load_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("L")
        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.BILINEAR
        )

        array = np.asarray(image, dtype=np.float32)

    return array / 255.0


# =====================================
# HOG EXTRACTION
# =====================================

def extract_hog(image):
    features = hog(
        image,
        orientations=HOG_PARAMS["orientations"],
        pixels_per_cell=HOG_PARAMS["pixels_per_cell"],
        cells_per_block=HOG_PARAMS["cells_per_block"],
        block_norm=HOG_PARAMS["block_norm"],
        transform_sqrt=True,
        feature_vector=True
    )

    return features.astype(np.float32)


# =====================================
# MAIN
# =====================================

def main():

    print("Loading metadata...")

    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    df = pd.read_csv(CSV_PATH)

    required = {"file_name", "category_name", "split"}

    if not required.issubset(df.columns):
        raise ValueError("Required CSV columns are missing.")

    if df["file_name"].duplicated().any():
        raise ValueError("Duplicate filenames found.")

    if df[["file_name", "category_name", "split"]].isna().any().any():
        raise ValueError("Missing values in required CSV columns.")

    expected_splits = {"train", "validation", "test"}

    if set(df["split"].unique()) != expected_splits:
        raise ValueError("Unexpected dataset partitions.")

    X = {}
    y = {}
    filenames = {}

    for split in ["train", "validation", "test"]:

        split_df = df[df["split"] == split].reset_index(drop=True)

        feature_list = []
        label_list = []
        filename_list = []

        print(f"\nExtracting HOG: {split} ({len(split_df)} images)")

        for row in tqdm(
            split_df.itertuples(index=False),
            total=len(split_df),
            desc=split
        ):

            filename = str(row.file_name)
            image_path = IMAGE_DIR / filename

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            try:
                image = load_image(image_path)
                feature = extract_hog(image)

            except Exception as error:
                raise RuntimeError(
                    f"Problem with image {filename}: {error}"
                ) from error

            feature_list.append(feature)
            label_list.append(str(row.category_name))
            filename_list.append(filename)

        X[split] = np.stack(feature_list)
        y[split] = np.asarray(label_list)
        filenames[split] = np.asarray(filename_list)

        print("Feature shape:", X[split].shape)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        X_train=X["train"],
        y_train=y["train"],
        files_train=filenames["train"],
        X_validation=X["validation"],
        y_validation=y["validation"],
        files_validation=filenames["validation"],
        X_test=X["test"],
        y_test=y["test"],
        files_test=filenames["test"]
    )

    print("\n========== HOG RESULTS ==========")
    print("Train:", X["train"].shape)
    print("Validation:", X["validation"].shape)
    print("Test:", X["test"].shape)
    print("Categories:", df["category_name"].nunique())
    print("Saved to:", OUTPUT_PATH)
    print("\nHOG EXTRACTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
