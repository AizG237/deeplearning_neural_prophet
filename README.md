# Prévision de Coca-Cola (KO) : NeuralProphet, GARCH, MLflow et réentraînement automatique

Prévision des log-rendements et de la volatilité de KO à 1-5 séances, avec un banc d'évaluation
rigoureux (backtest glissant, baselines, tests statistiques), un suivi des expériences dans **MLflow
(DagsHub)**, une **boucle de réentraînement** champion / challenger surveillée, et un tableau de bord
**Streamlit**.

- Travail initial : [notebooks/00_version_initiale_fono.ipynb](notebooks/00_version_initiale_fono.ipynb) (PR #1)
- Revue de ce travail : [REVIEW.md](REVIEW.md)
- Méthode détaillée : [docs/METHODE.md](docs/METHODE.md)
- Le notebook de correction `notebooks/ko_neuralprophet_backtest.ipynb` (PR #2) est remplacé par ce package. Il lisait les prévisions de NeuralProphet sur la dernière ligne de `predict`, où seule `yhat5` est renseignée : les horizons 1 à 4 étaient vides (NaN). Le package utilise `predict(raw=True)` (colonnes `step0` à `step4` d'une même origine).

## Résultats principaux

### 1. NeuralProphet ne bat pas le naïf sur la moyenne

Backtest glissant du 2024-07-17 au 2026-12-04 (596 origines, 5 fenêtres de 120 séances, aucune donnée future).

**Moyenne** (MASE < 1 : meilleur que le naïf ; p = DM unilatéral contre le naïf)

| Modèle | MASE (moy. 5 horizons) | MASE h=1 | Exactitude directionnelle | p (DM) |
|---|---|---|---|---|
| drift | 0.997 | 1.000 | 0.53 | 0.273 |
| naive | 1.000 | 1.000 | n/d | - |
| np_exog | 1.016 | 1.011 | 0.52 | 0.882 |
| np | 1.059 | 1.026 | 0.52 | 0.988 |
| ma20 | 1.768 | 2.604 | 0.50 | 1.000 |

**Volatilité** (QLIKE : plus bas = mieux ; couverture visée 90 % ; VaR 95 % : dépassements visés 5 %)

| Modèle | QLIKE | Couverture 90 % | Dépassements VaR | Kupiec p | Christoffersen p | p (DM vs EWMA) |
|---|---|---|---|---|---|---|
| garch | -7.081 | 90.4% | 4.4% | 0.466 | 0.123 | 0.050 |
| gjr_t | -7.074 | 89.5% | 4.7% | 0.733 | 0.096 | 0.212 |
| ewma | -7.062 | 89.7% | 4.5% | 0.593 | 0.109 | - |
| har | -7.059 | 91.1% | 3.2% | 0.030 | 0.632 | 0.532 |


Lecture :
- **Aucun modèle de moyenne ne bat « demain = aujourd'hui »** de façon significative. NeuralProphet
  sur rendements fait un peu moins bien que le naïf (MASE 1,059) ; les sous-jacents (PEP, XLP,
  S&P 500, VIX) réduisent l'écart (1,016) sans le combler. L'exactitude directionnelle reste
  proche de 50 %. C'est le résultat attendu pour une action très liquide, et il invalide la
  conclusion « modèle validé, déployable » du notebook initial.
- **La volatilité, elle, se prévoit.** Les intervalles à 90 % sont bien calibrés (89-91 %) et la VaR
  passe les tests de Kupiec et de Christoffersen pour EWMA, GARCH et GJR-t. GARCH(1,1) a la meilleure
  QLIKE, à la limite de la significativité contre l'EWMA (p = 0,050). HAR est trop prudent
  (3,2 % de dépassements, Kupiec p = 0,03).

### 2. Réentraîner aide, mais pas à n'importe quelle fréquence (simulation 2019-2026)

La boucle a été rejouée séance par séance sur 1 988 origines (`ko replay`, résultats dans
`artifacts/replay/`) :

| Constat (volatilité, perte QLIKE) | Test de Diebold-Mariano |
|---|---|
| GJR-t réentraîné chaque semaine bat GJR-t jamais réentraîné | p = 0,022 |
| Réentraînement hebdomadaire contre mensuel : aucune différence | p = 0,31 |
| Fenêtre croissante contre fenêtre glissante de 3 ans : la croissante fait mieux (non significatif) | p = 0,09 |
| La sélection automatique champion / challenger bat l'EWMA seule | p = 0,009 |
| La sélection automatique bat le GJR-t jamais réentraîné | p = 0,041 |

Un modèle jamais réentraîné voit sa VaR se dégrader (5,9 % de dépassements au lieu de 5 %, couverture
87 % au lieu de 90 %). Pour la moyenne, la dérive bat le naïf de façon tout juste significative
(p = 0,04) mais négligeable (MASE 0,996) ; la sélection automatique ne fait pas mieux que le naïf.

**Réponse à « le modèle s'améliore-t-il avec le temps ? »** : réentraîner régulièrement maintient la
qualité des prévisions de volatilité et des intervalles ; un réentraînement mensuel suffit ; aucun
réentraînement ne rend la moyenne prévisible.


## Architecture

```
configs/config.toml        toute la configuration (tickers, horizons, candidats, règles de promotion)
data/raw/prices.csv        instantané figé des cours (+ prices.meta.json : empreinte SHA-256)
src/ko_forecast/
  data.py                  téléchargement Yahoo, instantané, table de modélisation (rendements, Garman-Klass)
  models/                  baselines, NeuralProphet (rendements, sous-jacents), EWMA, GARCH, GJR-t, HAR
  evaluation.py            backtest glissant, MASE, QLIKE, couverture, Diebold-Mariano, Kupiec, Christoffersen
  gate.py                  contrôle de promotion champion / challenger
  ledger.py                registre des prévisions en ajout seul
  monitoring.py            performance live glissante, dérive des données
  tracking.py              MLflow (DagsHub ou local), modèle pyfunc, Model Registry (alias champion)
  pipeline.py              tâches : backtest, predict, evaluate, retrain, daily
  replay.py                simulation des politiques de réentraînement sur 2019-2026
  experiments.py           Optuna et sensibilité à la graine (NeuralProphet)
artifacts/                 résultats lus par l'application (champion, registre, surveillance, backtest, simulation)
app/streamlit_app.py       tableau de bord (léger : ni torch ni NeuralProphet)
.github/workflows/         boucle quotidienne (daily.yml) et tests (tests.yml)
```

## Installation

```bash
uv sync --all-extras          # Python 3.11, torch CPU, NeuralProphet 0.9, MLflow 2.x
cp .env.example .env          # puis renseigner le token DagsHub (sinon MLflow local : mlflow.db)
uv run pytest -q
```

## Commandes

| Commande | Rôle |
|---|---|
| `uv run ko update-data` | télécharge et fige les données |
| `uv run ko backtest [--no-np]` | backtest glissant de toutes les combinaisons moyenne x volatilité |
| `uv run ko replay [--with-np]` | rejoue les politiques de réentraînement sur l'historique |
| `uv run ko tune --trials 20` | Optuna sur NeuralProphet (fenêtre de validation, avant le test) |
| `uv run ko seeds --n 10` | sensibilité de NeuralProphet à la graine |
| `uv run ko retrain` | réentraînement + contrôle de promotion + enregistrement MLflow |
| `uv run ko predict` / `ko evaluate` | prévision du jour / évaluation des prévisions échues |
| `uv run ko daily` | boucle complète (ce que lance la CI chaque soir) |
| `uv run streamlit run app/streamlit_app.py` | tableau de bord en local |
| `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` | MLflow local |

## Boucle de réentraînement

Chaque soir de bourse (GitHub Actions, 22:30 UTC) :

1. téléchargement des cours ;
2. évaluation des prévisions échues du registre et surveillance (performance glissante, dérive) ;
3. réentraînement le vendredi, ou plus tôt sur alerte (au plus une fois tous les 5 jours) ;
4. prévision des 5 prochaines séances par le champion, la baseline et les challengers ;
5. commit de `data/raw` et `artifacts/` : Streamlit Cloud se met à jour.

Le champion est la combinaison d'un modèle de moyenne et d'un modèle de volatilité. Un challenger
ne le remplace que s'il le bat significativement (Diebold-Mariano unilatéral, p < 0,05) sur les
26 dernières semaines ; pour la volatilité, sa VaR doit aussi passer le test de Kupiec. Si le naïf
bat significativement le champion, retour au naïf. Chaque décision est journalisée dans MLflow et
dans `artifacts/retrain_history.csv`.

Le modèle enregistré dans MLflow est une « recette » (spécification, configuration, date de coupure) :
il se ré-estime de façon déterministe au chargement. Il n'y a donc ni fichier torch à désérialiser,
ni chargement non sécurisé (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`), contrairement au notebook initial.

```python
import mlflow
model = mlflow.pyfunc.load_model("models:/ko-forecaster@champion")
model.predict(build_dataset())   # 5 lignes : rendement, écart-type, intervalle 90 %, prix
```

## Mise en service

### MLflow sur DagsHub
1. Sur dagshub.com, se connecter avec GitHub et **connecter le dépôt** `AizG237/deeplearning_neural_prophet`.
2. Copier le token (User settings > Tokens).
3. En local : `.env` (voir `.env.example`). Dans GitHub : Settings > Secrets and variables > Actions,
   créer `MLFLOW_TRACKING_URI` (`https://dagshub.com/AizG237/deeplearning_neural_prophet.mlflow`),
   `MLFLOW_TRACKING_USERNAME` (`AizG237`) et `MLFLOW_TRACKING_PASSWORD` (le token).
4. Lancer une première fois `ko backtest` et `ko replay` pour peupler les expériences, puis le workflow
   `daily-pipeline` (onglet Actions > Run workflow, tâche `retrain`).

### Streamlit Community Cloud
1. share.streamlit.io > Create app > dépôt `AizG237/deeplearning_neural_prophet`, branche `main`,
   fichier `app/streamlit_app.py`, Python 3.11.
2. Les dépendances viennent de `app/requirements.txt` (streamlit, pandas, numpy, plotly : environ
   150 Mo installés). torch et NeuralProphet (plus de 1 Go) ne sont jamais installés sur Streamlit :
   l'application ne fait que lire `data/` et `artifacts/`, ce qui la garde largement sous les limites
   de l'offre gratuite. Les calculs lourds tournent dans GitHub Actions.

## Reproductibilité

- Versions figées par `uv.lock` (torch 2.5.1 CPU, NeuralProphet 0.9.0, MLflow 2.22, SQLAlchemy < 2.1).
- Données figées dans `data/raw/prices.csv` ; chaque run MLflow porte l'empreinte SHA-256 des données
  et le commit git.
- Graines fixées ; un même NeuralProphet (spécification, coupure) est reconstruit à l'identique.
