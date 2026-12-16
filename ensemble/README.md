
# T5 — Ensemble Learning

Depuis la racine du dépôt :

```bash
pip install -r requirements.txt
python ensemble/train_ensembles.py
streamlit run app/app.py
```

Les expériences utilisent `results/features/lbp_features.npz`, déjà fourni dans le dépôt. Les modèles et métriques sont sauvegardés dans `results/models/` et `results/ensemble/`.

Les performances AdaBoost/Stacking portent sur LBP. Elles ne doivent pas être présentées comme une comparaison parfaitement contrôlée avec DINO, qui utilise des représentations visuelles différentes.
