# T5 — Ensembles et évaluation comparative (Membre 5)

## Méthodologie

AdaBoost et Stacking ont été entraînés sur les caractéristiques LBP déjà calculées et fournies dans `results/features/lbp_features.npz`. Les partitions train (3 500), validation (750) et test (750) existantes ont été conservées. Les modèles ont été ajustés sur train, observés sur validation, puis évalués sur test.

- **AdaBoost** : 100 arbres de décision faibles (profondeur maximale 2), taux d'apprentissage 0,5.
- **Stacking** : Random Forest et SVC probabiliste comme modèles de base ; Random Forest comme méta-classifieur ; validation croisée à 3 plis pour générer les prédictions hors-fold.

## Résultats mesurés

| Modèle | Représentation | Accuracy validation | F1 macro validation | Accuracy test | F1 macro test |
|---|---|---:|---:|---:|---:|
| LBP + Random Forest (résultat existant) | LBP | 20,13 % | 0,179 | 15,20 % | 0,140 |
| AdaBoost | LBP | 18,13 % | 0,164 | 18,40 % | 0,174 |
| Stacking | LBP | 22,13 % | 0,201 | 17,33 % | 0,166 |
| HOG + Random Forest optimisé | HOG | 31,73 %* | 0,295* | 29,20 % | 0,256 |
| DINO fine-tuné | DINO | 57,07 % | 0,552 | 58,53 % | 0,587 |

*Pour HOG + Random Forest, la valeur de validation provient de l'expérience d'optimisation ; le résultat test est celui rapporté dans le rapport technique.*

## Interprétation

Sur les caractéristiques LBP, AdaBoost obtient 18,40 % d'accuracy et 0,174 de F1 macro sur le test. Il dépasse le LBP + Random Forest initial (15,20 % et 0,140), mais reste inférieur au modèle HOG + Random Forest (29,20 %) et au modèle DINO fine-tuné (58,53 %).

Stacking obtient 17,33 % d'accuracy et 0,166 de F1 macro sur le test. Il est légèrement supérieur au LBP + Random Forest initial en accuracy et F1 macro, mais inférieur à AdaBoost sur le test. Son score de validation (22,13 %) est supérieur à son score de test (17,33 %), ce qui indique une généralisation encore limitée.

Les résultats confirment que la combinaison de classifieurs ne garantit pas automatiquement une amélioration. La qualité de la représentation des images joue un rôle essentiel : l'histogramme LBP de faible dimension (10 caractéristiques) décrit principalement la texture et perd une partie de l'information de forme et de contexte.

## Limites méthodologiques

Cette comparaison doit être interprétée avec prudence : AdaBoost et Stacking utilisent LBP, HOG + Random Forest utilise HOG et DINO utilise des représentations apprises. Il ne s'agit donc pas d'une comparaison où seule l'architecture du classifieur varie. Pour une comparaison contrôlée, il faudrait appliquer plusieurs classifieurs à une même représentation et conserver le même protocole de sélection sur validation.

Le score de confiance affiché par l'application est un score de sortie du classifieur et n'est pas calibré ; il ne doit pas être interprété comme une probabilité certaine.

## Intégration et démonstration

L'application Streamlit `app/app.py` permet de charger une image, d'extraire ses caractéristiques LBP avec le même paramétrage que l'entraînement, puis d'afficher la classe prédite par le modèle Stacking sauvegardé. Elle nécessite d'exécuter `python ensemble/train_ensembles.py` une première fois pour créer `results/models/stacking_lbp.joblib`.

Commandes depuis la racine du dépôt :

```bash
pip install -r requirements.txt
python ensemble/train_ensembles.py
streamlit run app/app.py
```

## Conclusion

AdaBoost fournit la meilleure performance test parmi les deux méthodes d'ensemble expérimentées sur LBP, avec 18,40 % d'accuracy et 0,174 de F1 macro. Cependant, DINO fine-tuné reste le meilleur modèle global mesuré dans le projet. Les ensembles constituent une piste intéressante, mais leur efficacité dépend fortement de la qualité et de la complémentarité des représentations et des modèles combinés.
