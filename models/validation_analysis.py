import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score
)

FEATURE_PATH = Path("results/features/hog_features.npz")
OUTPUT_DIR = Path("results/classification")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load HOG features
data = np.load(FEATURE_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_validation"]
y_val = data["y_validation"]

# Train the baseline model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training HOG + Random Forest...")
model.fit(X_train, y_train)

# Validation predictions only
y_pred = model.predict(X_val)

print("\nVALIDATION RESULTS")
print("Accuracy:", round(accuracy_score(y_val, y_pred), 4))
print("Macro F1:", round(f1_score(y_val, y_pred, average="macro"), 4))

print("\nClassification report:")
print(classification_report(y_val, y_pred, zero_division=0))

# Confusion matrix
labels = sorted(np.unique(y_val))

cm = confusion_matrix(y_val, y_pred, labels=labels)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

fig, ax = plt.subplots(figsize=(11, 9))
display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)

plt.title("HOG + Random Forest - Validation Confusion Matrix")
plt.tight_layout()

output_path = OUTPUT_DIR / "hog_rf_validation_confusion_matrix.png"
plt.savefig(output_path, dpi=300)
plt.show()

print("\nConfusion matrix saved to:", output_path)

# Save per-class metrics
report = classification_report(
    y_val,
    y_pred,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "hog_rf_validation_report.csv"
)

print("Classification report saved.")
