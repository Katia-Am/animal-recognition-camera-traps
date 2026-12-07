import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

FEATURE_PATH = Path("results/features/hog_features.npz")
OUTPUT_DIR = Path("results/classification")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(FEATURE_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_validation"]
y_val = data["y_validation"]

# Configurations to compare
configs = [
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
    {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 1},
    {"n_estimators": 300, "max_depth": 30, "min_samples_leaf": 2},
    {"n_estimators": 500, "max_depth": 30, "min_samples_leaf": 1},
    {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 3},
]

results = []

for i, config in enumerate(configs, start=1):
    print(f"\nExperiment {i}/{len(configs)}")
    print(config)

    model = RandomForestClassifier(
        **config,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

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
        **config,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="macro_f1",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "random_forest_tuning.csv",
    index=False
)

print("\n========== VALIDATION COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nBest configuration:")
print(results_df.iloc[0].to_dict())

print("\nResults saved successfully.")
