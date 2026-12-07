from pathlib import Path
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier

FEATURES_PATH = Path("results/features/hog_features.npz")
MODEL_PATH = Path("results/models/hog_random_forest.joblib")

data = np.load(FEATURES_PATH, allow_pickle=True)

X_train = data["X_train"]
y_train = data["y_train"]

print("Training data:", X_train.shape)
print("Training labels:", y_train.shape)

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining the final model...")
model.fit(X_train, y_train)

saved_data = {
    "model": model,
    "image_size": (128, 128),
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": True
}

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(saved_data, MODEL_PATH)

print("\nModel saved successfully!")
print("File:", MODEL_PATH)
print("Classes:", model.classes_)
