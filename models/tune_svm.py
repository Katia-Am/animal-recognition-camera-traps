import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

FEATURE_DIR = Path("results/features")
OUTPUT_DIR = Path("results/classification")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

configs = [
    {"kernel": "rbf", "C": 1, "gamma": "scale"},
    {"kernel": "rbf", "C": 10, "gamma": "scale"},
    {"kernel": "rbf", "C": 50, "gamma": "scale"},
    {"kernel": "rbf", "C": 100, "gamma": "scale"},
    {"kernel": "rbf", "C": 10, "gamma": 0.001},
    {"kernel": "linear", "C": 1, "gamma": "scale"},
    {"kernel": "linear", "C": 10, "gamma": "scale"},
]

results = []

for method in ["hog", "lbp"]:

    print("\n" + "=" * 45)
    print("FEATURE METHOD:", method.upper())
    print("=" * 45)

    data = np.load(FEATURE_DIR / f"{method}_features.npz")

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_validation"]
    y_val = data["y_validation"]

    for i, config in enumerate(configs, start=1):

        print(f"\nExperiment {i}/{len(configs)}")
        print(config)

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                **config,
                class_weight="balanced"
            ))
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)
        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro"
        )

        print("Accuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))

        results.append({
            "features": method.upper(),
            **config,
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "macro_f1",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "svm_tuning.csv",
    index=False
)

print("\n========== SVM VALIDATION COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nBest configuration:")
print(results_df.iloc[0].to_dict())

print("\nResults saved successfully.")
