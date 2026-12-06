# Revue du travail : prévision de l'action Coca-Cola (KO) avec NeuralProphet

Objet de la revue : `fono.ipynb` (PR #1, 47 cellules, non encore mergée).

## 1. État du repository

- `main` ne contient que le `.gitignore` (template Python). Le livrable est uniquement dans la PR #1, ouverte depuis un fork.
- La PR ajoute un seul fichier, `fono.ipynb`. Elle précise qu'un push direct était impossible (pas collaborateur).
- Absents : README, `requirements.txt` / `environment.yml`, LICENSE, structure `src/` `data/` `models/`, tests, script d'inférence.
- Le modèle sauvegardé (`modele_KO.np`) et les données (`KO.csv`, fallback du notebook) ne sont pas livrés.
- Environnement non reproductible : seul le noyau « env_pytorch 3.11.9 » est indiqué, et seule la version de NeuralProphet (0.9.0) apparaît dans une sortie.
- Nom de fichier non descriptif, un seul commit.

## 2. Points positifs

- Split chronologique 70/15/15, sans mélange aléatoire.
- Bornes IQR calculées sur le train uniquement (pas de fuite) ; outliers conservés avec une justification pertinente (mouvements réels, COVID).
- Pipeline clair : collecte, nettoyage, EDA, split, modèle, évaluation, sauvegarde, avec interprétations rédigées.
- Graine fixée, fallback CSV si yfinance est indisponible, sorties conservées dans le notebook.
- Bonne lecture de l'ACF : les rendements sont peu prévisibles linéairement.

## 3. Problèmes (par gravité)

1. **Aucune baseline.** Un cours boursier est proche d'une marche aléatoire. Le graphique réel vs prédit montre le décalage typique d'un modèle de persistance. Estimation non vérifiée : la MAE test (1,03 USD) est probablement égale ou supérieure à celle du naïf « demain = aujourd'hui » (~0,7 USD). Manquent aussi dérive, ARIMA/ETS et MASE. La conclusion « validé, déployable » n'est pas démontrée.
2. **Évaluation incohérente avec l'objectif.** Le modèle prévoit 5 jours (`n_forecasts=5`) mais le test n'évalue que `yhat1`. Les métriques de validation de NeuralProphet moyennent les 5 horizons, celles du test portent sur 1 seul : la comparaison val/test n'est pas équivalente. Les chiffres cités (val MAE 0,715 / RMSE 0,936) diffèrent des sorties (0,704 / 0,928). 416 points évalués sur 449, faute de contexte de lags.
3. **Niveaux non stationnaires.** Le modèle prédit le cours, et le test (65 → 100 USD) sort de la plage d'entraînement. Aucun test de stationnarité. Tendance linéaire et saisonnalité annuelle par défaut non justifiées. Effets jour/mois interprétés sans test de significativité.
4. **Aucun réglage.** Learning rate fixe (0,01) alors que NeuralProphet sait le déterminer, lags/couches/époques posés sans essai, `early_stopping=True` jamais déclenché (60 époques complètes), split unique, ni validation croisée temporelle ni backtest glissant.
5. **Conclusions trop fortes.** « Aucun surapprentissage » alors que la MAE passe de 0,53 (train) à 0,70 (val) puis 1,03 (test, horizon plus facile). L'EDA conclut à la difficulté de prévoir, la conclusion finale affirme une bonne qualité.
6. **Jours fériés imputés.** Avec `freq="B"`, 76 / 19 / 16 dates fictives sont interpolées (train / val / test). Le modèle apprend et est testé en partie sur des valeurs synthétiques ; « ces points n'affectent pas l'évaluation » est inexact pour les lags.
7. **Information inutilisée.** Open, High, Low, Volume téléchargés puis jetés ; aucun régresseur exogène.
8. **Aucune incertitude chiffrée** (quantiles, prédiction conforme).
9. **Sauvegarde/chargement.** `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` désactive la protection de `torch.load` (exécution de code arbitraire possible). Le rechargement n'est pas vérifié (pas de comparaison des prédictions).

## 4. Qualité du code et de la rédaction

- Configuration dupliquée ou ignorée : `TRAIN_P` / `VAL_P` / `FREQ` définis puis recodés en dur.
- Imports éparpillés, cellules de bruit (signature de `NeuralProphet`, `print(model)`, cellules de debug 33, 34, 36).
- `warnings.filterwarnings("ignore")` et logs coupés : alertes utiles masquées.
- Fautes (« NEURAL PROHET », « CONFIGUIRATION », « CONTRUCTION », « SAUVEGRDE »), accents mélangés, phrase cassée en cellule 39, titres mal formés en cellule 16.
- EDA faite sur l'ensemble des données, test inclus (sans effet sur le modèle, mais peu propre).

## 5. Attendu pour un travail à l'état de l'art

1. Baselines : naïf, dérive, naïf saisonnier, ARIMA/ETS.
2. Cible stationnaire : log-rendements ou delta.
3. Évaluation sur les 5 horizons, backtest glissant sur plusieurs fenêtres.
4. Métriques adaptées : MASE, exactitude directionnelle, test de Diebold-Mariano ; en probabiliste, CRPS et couverture des intervalles.
5. Réglage systématique (Optuna) et early stopping effectif.
6. Autres modèles : N-HiTS, PatchTST, TFT (NeuralForecast, Darts) ; modèles fondation (Chronos, TimesFM, Moirai) ; GARCH pour la volatilité.
7. Régresseurs exogènes : volume, indice de marché, VIX, taux.
8. Intervalles par quantiles et prédiction conforme.
9. Reproductibilité : dépendances épinglées, données figées, script d'inférence, README avec résultats.

## 6. Verdict

| Aspect | Note |
|---|---|
| Pipeline et rigueur de base | Bon |
| Présentation, EDA | Correct à bon |
| Rigueur d'évaluation | Insuffisant |
| Modélisation | Insuffisant |
| Conclusions (« validé, déployable ») | Non justifiées en l'état |
| Repository | Insuffisant |

Travail de niveau débutant avancé : démarche ordonnée et lisible, mais sans preuve que le modèle apporte de la valeur par rapport à la baseline triviale.

Les points chiffrés sur la baseline sont des estimations : le notebook n'a pas pu être réexécuté (données absentes).

## 7. Notebook de correction

Ces recommandations sont mises en œuvre et exécutées dans le package `src/ko_forecast` (voir README.md) : baselines, log-rendements, 5 horizons, backtest glissant, MASE, Diebold-Mariano, exactitude directionnelle, intervalles 90 %, volatilité (EWMA, GARCH, GJR-t, HAR), MLflow et réentraînement automatique. Le premier notebook de correction (`ko_neuralprophet_backtest.ipynb`) a été retiré : il lisait mal les prévisions multi-horizons de NeuralProphet.
