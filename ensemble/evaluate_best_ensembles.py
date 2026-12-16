
"""Final evaluation of the best tuned ensemble models.
Training + validation are used for fitting.
The test set is used only for final evaluation.
Run: python ensemble/evaluate_best_ensembles.py
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "features" / "lbp_features.npz"
OUT = ROOT / "results" / "ensemble"
MODEL_DIR = ROOT / "results" / "models"

OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

d = np.load(DATA)

# Combine training and validation data
X_train = np.concatenate([d["X_train"], d["X_validation"]])
y_train = np.concatenate([d["y_train"], d["y_validation"]])

# Keep test data separate
X_test = d["X_test"]
y_test = d["y_test"]

print("Training images:", len(y_train))
print("Test images:", len(y_test))

models = {
    "AdaBoost_LBP_Optimized": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(
            max_depth=2,
            class_weight="balanced",
            random_state=42
        ),
        n_estimators=200,
        learning_rate=1.0,
        random_state=42
    ),

    "Stacking_LBP_Optimized": StackingClassifier(
        estimators=[
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=100,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            ),
            (
                "svm",
                make_pipeline(
                    StandardScaler(),
                    SVC(
                        C=5,
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=42
                    )
                )
            )
        ],
        final_estimator=RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        cv=3,
        stack_method="predict_proba",
        n_jobs=-1
    )
}

rows = []

for name, model in models.items():
    print(f"\n========== {name} ==========", flush=True)

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "model": name,
        "features": "LBP",
        "split": "test",
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, predictions, average="macro", zero_division=0
        )
    }

    rows.append(metrics)

    print(json.dumps(metrics, indent=2))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    labels = sorted(np.unique(np.concatenate([y_test, predictions])))

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=labels,
        display_labels=labels,
        xticks_rotation=45,
        cmap="Blues",
        ax=ax,
        values_format="d"
    )

    ax.set_title(f"{name} - Final Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(
        OUT / f"{name.lower()}_confusion_matrix.png",
        dpi=180
    )
    plt.close(fig)

    model_path = MODEL_DIR / f"{name.lower()}.joblib"
    joblib.dump(model, model_path)
    print("Saved model:", model_path)

# Save final metrics separately
results = pd.DataFrame(rows)
metrics_path = OUT / "optimized_final_metrics.csv"
results.to_csv(metrics_path, index=False)

print("\n========== FINAL TEST RESULTS ==========")
print(results.to_string(index=False))
print("\nMetrics saved to:", metrics_path)
