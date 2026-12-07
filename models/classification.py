import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

FEATURE_DIR = Path("results/features")
OUTPUT_DIR = Path("results/classification")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_features(method):
    data = np.load(FEATURE_DIR / f"{method}_features.npz")

    return (
        data["X_train"],
        data["y_train"],
        data["X_validation"],
        data["y_validation"],
        data["X_test"],
        data["y_test"]
    )

def create_models():
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced"
        ))
    ])

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return {
        "SVM": svm,
        "RandomForest": rf
    }

def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
    }

def main():
    results = []

    for method in ["hog", "lbp"]:
        print("\n" + "=" * 50)
        print("FEATURE METHOD:", method.upper())
        print("=" * 50)

        X_train, y_train, X_val, y_val, X_test, y_test = load_features(method)

        for model_name, model in create_models().items():
            print(f"\nTraining {model_name} with {method.upper()}...")

            model.fit(X_train, y_train)

            # Validation evaluation
            val_pred = model.predict(X_val)
            val_metrics = evaluate(y_val, val_pred)

            print("\nValidation results:")
            for metric, value in val_metrics.items():
                print(f"{metric}: {value:.4f}")

            # Store validation results
            results.append({
                "features": method.upper(),
                "model": model_name,
                "dataset": "validation",
                **val_metrics
            })

            # Save model predictions on the test set for final reporting
            test_pred = model.predict(X_test)
            test_metrics = evaluate(y_test, test_pred)

            print("\nTest results:")
            for metric, value in test_metrics.items():
                print(f"{metric}: {value:.4f}")

            print("\nClassification report (test):")
            print(classification_report(
                y_test,
                test_pred,
                zero_division=0
            ))

            results.append({
                "features": method.upper(),
                "model": model_name,
                "dataset": "test",
                **test_metrics
            })

            np.save(
                OUTPUT_DIR / f"{method}_{model_name.lower()}_test_predictions.npy",
                test_pred
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUTPUT_DIR / "classification_results.csv",
        index=False
    )

    print("\n========== COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\nResults saved in:", OUTPUT_DIR.resolve())

if __name__ == "__main__":
    main()
