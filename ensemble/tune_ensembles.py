
"""Tune AdaBoost and Stacking using training and validation LBP features.
The test set is deliberately not used during tuning.
Run: python ensemble/tune_ensembles.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "features" / "lbp_features.npz"
OUT = ROOT / "results" / "ensemble"
OUT.mkdir(parents=True, exist_ok=True)

d = np.load(DATA)
Xtr, ytr = d["X_train"], d["y_train"]
Xv, yv = d["X_validation"], d["y_validation"]

results = []

# 1. AdaBoost configurations
print("\n========== ADABOOST ==========")

for depth in [1, 2, 3]:
    for n_estimators in [100, 200]:
        for learning_rate in [0.1, 0.5, 1.0]:

            model = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=depth,
                    class_weight="balanced",
                    random_state=42
                ),
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                random_state=42
            )

            model.fit(Xtr, ytr)
            pred = model.predict(Xv)

            acc = accuracy_score(yv, pred)
            f1 = f1_score(yv, pred, average="macro", zero_division=0)

            results.append({
                "model": "AdaBoost",
                "parameters": f"depth={depth}, estimators={n_estimators}, lr={learning_rate}",
                "accuracy": acc,
                "f1_macro": f1
            })

            print(
                f"depth={depth}, estimators={n_estimators}, "
                f"lr={learning_rate} -> accuracy={acc:.4f}, F1={f1:.4f}",
                flush=True
            )

# 2. Stacking configurations
print("\n========== STACKING ==========")

for rf_trees in [100, 200]:
    for svm_c in [1, 3, 5]:

        model = StackingClassifier(
            estimators=[
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=rf_trees,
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
                            C=svm_c,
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

        model.fit(Xtr, ytr)
        pred = model.predict(Xv)

        acc = accuracy_score(yv, pred)
        f1 = f1_score(yv, pred, average="macro", zero_division=0)

        results.append({
            "model": "Stacking",
            "parameters": f"rf_trees={rf_trees}, svm_C={svm_c}",
            "accuracy": acc,
            "f1_macro": f1
        })

        print(
            f"rf_trees={rf_trees}, svm_C={svm_c} "
            f"-> accuracy={acc:.4f}, F1={f1:.4f}",
            flush=True
        )

# 3. Save and display results
df = pd.DataFrame(results)
df = df.sort_values(
    by=["model", "f1_macro"],
    ascending=[True, False]
)

output = OUT / "tuning_results.csv"
df.to_csv(output, index=False)

print("\n========== BEST CONFIGURATIONS ==========")
for name in ["AdaBoost", "Stacking"]:
    best = df[df["model"] == name].iloc[0]
    print(f"\n{name}:")
    print(best.to_string())

print(f"\nResults saved to: {output}")
