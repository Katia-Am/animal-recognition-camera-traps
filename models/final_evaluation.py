import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

FEATURE_PATH = Path("results/features/hog_features.npz")
OUTPUT_DIR = Path("results/classification")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load HOG features
data = np.load(FEATURE_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_test = data["X_test"]
y_test = data["y_test"]

# Best model selected using validation
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training final HOG + Random Forest model...")
model.fit(X_train, y_train)

# Final test evaluation
print("\nEvaluating on test set...")
y_pred = model.predict(X_test)

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision_macro": precision_score(
        y_test, y_pred, average="macro", zero_division=0
    ),
    "recall_macro": recall_score(
        y_test, y_pred, average="macro", zero_division=0
    ),
    "f1_macro": f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )
}

print("\n========== FINAL TEST RESULTS ==========")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nClassification report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# Save metrics
pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "final_test_metrics.csv",
    index=False
)

# Save predictions
np.save(
    OUTPUT_DIR / "final_test_predictions.npy",
    y_pred
)

# Confusion matrix
labels = sorted(np.unique(y_test))

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

fig, ax = plt.subplots(figsize=(11, 9))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)

plt.title("Final Model - HOG + Random Forest")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_test_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nFinal results saved in:", OUTPUT_DIR.resolve())
