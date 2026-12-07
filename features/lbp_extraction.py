import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from skimage.feature import local_binary_pattern
from tqdm import tqdm

# Paths
CSV_PATH = Path("data/metadata/cct_selected_5000_metadata.csv")
IMAGE_DIR = Path("data/raw/images")
OUTPUT_DIR = Path("results/features")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# LBP parameters
IMAGE_SIZE = (128, 128)
RADIUS = 1
N_POINTS = 8 * RADIUS
METHOD = "uniform"
N_BINS = N_POINTS + 2

def extract_lbp(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image)

    lbp = local_binary_pattern(
        image_array,
        N_POINTS,
        RADIUS,
        METHOD
    )

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, N_BINS + 1),
        range=(0, N_BINS)
    )

    hist = hist.astype("float32")
    hist /= (hist.sum() + 1e-7)

    return hist

def process_split(df, split_name):
    features = []
    labels = []
    filenames = []

    print(f"\nExtracting LBP: {split_name} ({len(df)} images)")

    for _, row in tqdm(df.iterrows(), total=len(df), desc=split_name):
        image_path = IMAGE_DIR / row["file_name"]

        try:
            feature = extract_lbp(image_path)
            features.append(feature)
            labels.append(row["category_name"])
            filenames.append(row["file_name"])
        except Exception as error:
            raise RuntimeError(
                f"Error processing {image_path}: {error}"
            )

    X = np.array(features, dtype=np.float32)
    y = np.array(labels)
    files = np.array(filenames)

    print("Feature shape:", X.shape)

    return X, y, files

def main():
    print("Loading metadata...")
    df = pd.read_csv(CSV_PATH)

    results = {}

    for split in ["train", "validation", "test"]:
        split_df = df[df["split"] == split].reset_index(drop=True)
        results[f"X_{split}"], results[f"y_{split}"], results[f"files_{split}"] = (
            process_split(split_df, split)
        )

    output_path = OUTPUT_DIR / "lbp_features.npz"

    np.savez_compressed(output_path, **results)

    print("\n========== LBP RESULTS ==========")
    for split in ["train", "validation", "test"]:
        print(split, results[f"X_{split}"].shape)

    print("Saved to:", output_path.resolve())
    print("\nLBP EXTRACTION COMPLETED SUCCESSFULLY")

if __name__ == "__main__":
    main()
