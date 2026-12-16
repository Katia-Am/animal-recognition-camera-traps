"""Train and evaluate AdaBoost and Stacking on the existing LBP features.
Run from the repository root: python ensemble/train_ensembles.py
The test set is used only after fitting; validation metrics are reported separately.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, ConfusionMatrixDisplay)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'features' / 'lbp_features.npz'
OUT = ROOT / 'results' / 'ensemble'
MODEL_DIR = ROOT / 'results' / 'models'
OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

if not DATA.exists():
    raise FileNotFoundError(f"Missing {DATA}. Generate LBP features first.")
d = np.load(DATA)
Xtr, ytr = d['X_train'], d['y_train']
Xv, yv = d['X_validation'], d['y_validation']
Xte, yte = d['X_test'], d['y_test']

models = {
    'AdaBoost_LBP': AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, class_weight='balanced', random_state=42),
        n_estimators=100, learning_rate=0.5, random_state=42
    ),
    'Stacking_LBP': StackingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                          class_weight='balanced', random_state=42, n_jobs=-1)),
            ('svm', make_pipeline(StandardScaler(), SVC(C=3, kernel='rbf',
                                                       probability=True, class_weight='balanced', random_state=42)))
        ],
        final_estimator=RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                               random_state=42, n_jobs=-1),
        cv=3, stack_method='predict_proba', n_jobs=-1
    )
}

def metrics(y, p):
    return {
        'accuracy': accuracy_score(y, p),
        'precision_macro': precision_score(y, p, average='macro', zero_division=0),
        'recall_macro': recall_score(y, p, average='macro', zero_division=0),
        'f1_macro': f1_score(y, p, average='macro', zero_division=0)
    }

rows = []
for name, model in models.items():
    print(f'\n=== {name} ===', flush=True)
    model.fit(Xtr, ytr)
    for split, X, y in [('validation', Xv, yv), ('test', Xte, yte)]:
        pred = model.predict(X)
        m = metrics(y, pred)
        rows.append({'model': name, 'features': 'LBP', 'split': split, **m})
        print(split, json.dumps(m, indent=2), flush=True)
        if split == 'test':
            print(classification_report(y, pred, zero_division=0), flush=True)
            labels = sorted(np.unique(np.concatenate([y, pred])))
            fig, ax = plt.subplots(figsize=(9, 8))
            ConfusionMatrixDisplay.from_predictions(y, pred, labels=labels,
                display_labels=labels, xticks_rotation=45, cmap='Blues', ax=ax, values_format='d')
            ax.set_title(f'{name} - Test confusion matrix')
            fig.tight_layout()
            fig.savefig(OUT / f'{name.lower()}_confusion_matrix.png', dpi=180)
            plt.close(fig)
    joblib.dump(model, MODEL_DIR / f'{name.lower()}.joblib')

pd.DataFrame(rows).to_csv(OUT / 'ensemble_metrics.csv', index=False)
print('\nSaved:', OUT / 'ensemble_metrics.csv')
print(pd.DataFrame(rows).to_string(index=False))
