# Coca-Cola (KO) : analyse du cours et prévision par NeuralProphet

Analyse du cours de l'action Coca-Cola (KO, 2015-2026) et prévision à 1-5 séances par **NeuralProphet**
(réseau AR-Net), menée avec un protocole de deep learning rigoureux et **servie via Streamlit** :

- cible stationnaire (log-rendements), hyperparamètres par **Optuna** sur une fenêtre de validation,
  **ensemble de graines**, sous-jacents en régresseurs retardés ;
- incertitude par **prédiction conforme adaptative** (ACI) ;
- évaluation par **backtest glissant** sur 596 séances jamais utilisées pour un choix, contre des
  références (naïf, dérive), **cinq autres architectures entraînées sur KO** (LSTM, N-HiTS, PatchTST,
  TFT, DLinear, via neuralforecast) et **cinq modèles fondation** en zero-shot (Chronos-Bolt, Chronos-2,
  TimesFM 2.5, TiRex), avec tests de Diebold-Mariano et **étude d'ablation** de chaque choix de conception ;
- explicabilité : courbes d'apprentissage, saillance des retards, importance des sous-jacents.

Compléments : modèles de volatilité (EWMA, GARCH, GJR-t, HAR, **LSTM sur la volatilité réalisée**), suivi **MLflow (DagsHub)**, boucle de
réentraînement champion / challenger (GitHub Actions) et simulation des politiques de réentraînement.

- Travail initial : [notebooks/00_version_initiale_fono.ipynb](notebooks/00_version_initiale_fono.ipynb) (PR #1), revu dans [REVIEW.md](REVIEW.md)
- Méthode détaillée : [docs/METHODE.md](docs/METHODE.md)

## Résultats

### 1. Ce que disent les données (`ko eda`)

| Constat | Mesure | Conséquence pour le modèle |
|---|---|---|
| Le log-cours n'est pas stationnaire | ADF p = 0,98 ; KPSS p = 0,01 | modéliser les log-rendements (ADF p < 1e-29) |
| Queues épaisses, asymétrie négative | kurtosis en excès 9,4 ; asymétrie -0,70 ; Jarque-Bera p ≈ 0 | perte MAE ; intervalles non gaussiens (conformes) |
| Faible mémoire de la moyenne | Ljung-Box (10 retards) p ≈ 2e-9, mais ACF très faibles | un AR-Net peut exploiter un signal, s'il existe hors échantillon |
| Volatilité en grappes | Ljung-Box sur r² p ≈ 0 | intervalles adaptatifs (ACI) ; GARCH en complément |

### 2. Étude principale : NeuralProphet contre références et état de l'art (`ko backtest`)

Backtest glissant du 17/07/2024 au 04/12/2026 : 596 origines, 5 fenêtres de 120 séances, aucune donnée
future. NeuralProphet est ré-entraîné toutes les 40 séances. MASE = erreur / erreur du naïf
(sous 1 : meilleur que « demain = aujourd'hui »), moyenne des horizons 1 à 5.

| Modèle | MASE | Exactitude directionnelle | Écart au naïf (DM, bilatéral) |
|---|---|---|---|
| Marche aléatoire avec dérive | 0,997 | 53 % | p = 0,55 |
| **Naïf** (référence) | 1,000 | – | – |
| Chronos-Bolt (modèle fondation, zero-shot) | 1,004 | 51 % | p = 0,49 |
| **NeuralProphet, ensemble de 5 graines** | 1,009 | 51 % | p = 0,44 |
| **NeuralProphet réglé** (modèle servi) | 1,012 | 52 % | p = 0,47 |
| NeuralProphet + sous-jacents | 1,013 | 53 % | p = 0,32 |
| NeuralProphet non réglé | 1,059 | 52 % | **p = 0,027 (pire)** |
| NeuralProphet sur le cours en niveau (notebook initial) | 1,099 | 50 % | **p = 0,0002 (pire)** |

**Étude d'ablation** (Diebold-Mariano unilatéral, p < 0,05 : le premier est significativement meilleur) :

| Choix de conception | p |
|---|---|
| Log-rendements plutôt que cours en niveau | **0,008** |
| Hyperparamètres Optuna plutôt que configuration initiale | **0,019** |
| Ensemble de graines plutôt que graine unique | 0,41 |
| Avec sous-jacents plutôt que sans | 0,53 |
| NeuralProphet plutôt que Chronos | 0,67 (équivalents) |

Lecture :
- **Les choix de conception du deep learning comptent, et significativement** : passer des cours aux
  rendements puis régler le réseau fait passer NeuralProphet de « significativement pire que le naïf »
  (l'approche du notebook initial) à « au niveau du naïf ».
- **Au niveau du naïf, c'est la limite du problème, pas celle du modèle** : le modèle fondation Chronos,
  pré-entraîné sur un très grand corpus, fait exactement pareil. Une action très liquide est proche d'une
  marche aléatoire ; l'autocorrélation détectée sur tout l'historique (Ljung-Box) ne se traduit pas en
  gain hors échantillon.
- **La graine compte autant que le réglage** : le meilleur essai Optuna (MASE de validation 1,017) donne
  1,058 ± 0,038 sur 5 graines. D'où l'ensemble de graines, et un test jamais utilisé pour un choix.
- **Sous-jacents** : seul le VIX a une importance par permutation positive (+1,4 % d'erreur quand on le
  mélange) ; PEP, XLP et le S&P 500 n'apportent rien au-delà du passé de KO.

### 3. Incertitude : la prévision conforme adaptative tient ses promesses

| Intervalle à 90 % autour de NeuralProphet | Couverture | VaR 95 % à 1 jour : dépassements | Kupiec p | Christoffersen p |
|---|---|---|---|---|
| **Conforme adaptatif (ACI)**, en production | **89,7 %** | 3,9 % | 0,18 | 0,90 |
| Conforme statique | 85,7 % | 5,0 % | 0,97 | 0,64 |
| GARCH(1,1) (complément) | 90,0 % | 4,2 % | 0,35 | 0,14 |
| EWMA (complément) | 89,1 % | 4,5 % | 0,59 | 0,11 |

Le conforme statique sous-couvre, car la volatilité du test n'est pas celle de la validation. ACI
corrige la largeur en ligne (pas γ = 0,05 fixé a priori ; de 0,01 à 0,1, la couverture reste entre 88 et
90 %). GARCH fait aussi bien sur la couverture et mieux en QLIKE : le contrôle de promotion choisit entre
les deux sur les 26 dernières semaines.

### 4. Compléments : réentraînement (simulation 2019-2026, `ko replay`)

Sur la volatilité, réentraîner GJR-t bat le modèle figé (DM p = 0,022), hebdomadaire et mensuel sont
équivalents (p = 0,31), et la sélection automatique champion / challenger bat l'EWMA seule (p = 0,009).
Un modèle jamais réentraîné voit sa VaR se dégrader (5,9 % de dépassements au lieu de 5 %).

## L'application Streamlit

`app/streamlit_app.py`, sept onglets :
1. **Analyse du cours** : cours, volatilité glissante, distribution, ACF, tests de stationnarité, sous-jacents ;
2. **Prévision NeuralProphet** : 5 prochaines séances avec intervalle ACI, comparée au naïf ;
3. **Dans le modèle** : hyperparamètres, courbes d'apprentissage, saillance des retards, importance des
   sous-jacents, essais Optuna, sensibilité à la graine, prévisions de validation ;
4. **Évaluation** : MASE par horizon, ablation, intervalles, stabilité par fenêtre ;
5. **Suivi et réentraînement** : prévisions live contre cours réalisés, dérive, historique des champions ;
6. **Compléments : volatilité** : GARCH & co, simulation des politiques de réentraînement ;
7. **Méthode**.

L'application ne fait que lire `data/` et `artifacts/` : ni torch ni NeuralProphet ne sont installés sur
Streamlit Cloud (`app/requirements.txt` : streamlit, pandas, numpy, plotly).

## Architecture

```
configs/config.toml        toute la configuration (hyperparamètres réglés, candidats, règles de promotion)
data/raw/prices.csv        cours figés (+ prices.meta.json : empreinte SHA-256)
src/ko_forecast/
  data.py                  téléchargement Yahoo, instantané, table de modélisation
  eda.py                   analyse exploratoire du cours
  models/neural.py         NeuralProphet (rendements, niveau, sous-jacents, ensemble), conforme, ACI
  models/nixtla.py         LSTM, N-HiTS, PatchTST, TFT, DLinear (neuralforecast) ; LSTM de volatilité
  models/foundation.py     Chronos-Bolt, Chronos-2, TimesFM 2.5, TiRex (zero-shot, prévision par lots)
  models/baselines.py      naïf, dérive, moyenne mobile
  models/volatility.py     EWMA, GARCH, GJR-t, HAR (compléments)
  evaluation.py            backtest glissant, métriques, Diebold-Mariano, Kupiec, Christoffersen, ACI
  experiments.py           Optuna (NeuralProphet et réseaux neuralforecast), sensibilité à la graine
  np_analysis.py           courbes d'apprentissage, saillance, importance des sous-jacents
  gate.py, ledger.py, monitoring.py, pipeline.py, replay.py, tracking.py   production et MLflow
app/streamlit_app.py       application
tests/                     tests (pas de fuite temporelle, métriques, NeuralProphet, neuralforecast, conforme, ACI)
```

## Installation et commandes

```bash
uv sync --all-extras          # Python 3.11, torch 2.5.1 CPU, NeuralProphet 0.9, neuralforecast 3.1, Chronos, TimesFM, TiRex, MLflow 2.x
cp .env.example .env          # token DagsHub (sinon MLflow local : mlflow.db)
uv run pytest -q
```

| Commande | Rôle | Durée (CPU) |
|---|---|---|
| `uv run ko update-data` | télécharge et fige les cours | secondes |
| `uv run ko eda` | analyse exploratoire | secondes |
| `uv run ko tune --trials 15` | Optuna sur NeuralProphet (validation) | ~35 min |
| `uv run ko seeds --n 5` | sensibilité à la graine | ~10 min |
| `uv run ko tune --model nhits --trials 10` | Optuna sur un réseau neuralforecast (lstm, nhits, patchtst, tft, tft_exog, dlinear, vol_lstm) | 10-80 min |
| `uv run ko backtest` | étude principale (ablation, architectures, modèles fondation, intervalles) | 3-5 h |
| `uv run ko backtest --only patchtst,tft` | calcule ces composants dans le cache (`artifacts/tmp/paths`), pour répartir le calcul sur plusieurs processus ; `ko backtest` assemble ensuite | |
| `uv run ko backtest --from-records` | recalcule les tables sans réentraîner | secondes |
| `uv run ko analyze` | analyse du modèle servi | ~3 min |
| `uv run ko daily` | boucle quotidienne (données, évaluation, réentraînement, prévision) | 5-25 min |
| `uv run ko replay` | simulation des politiques de réentraînement | ~10 min |
| `uv run streamlit run app/streamlit_app.py` | application en local | |

## Mise en service

### MLflow sur DagsHub
1. Sur dagshub.com, se connecter avec GitHub et connecter le dépôt `AizG237/deeplearning_neural_prophet`.
2. Créer un token (User settings > Tokens).
3. En local : `.env` (voir `.env.example`). Dans GitHub (Settings > Secrets and variables > Actions) :
   `MLFLOW_TRACKING_URI` = `https://dagshub.com/AizG237/deeplearning_neural_prophet.mlflow`,
   `MLFLOW_TRACKING_USERNAME` = `AizG237`, `MLFLOW_TRACKING_PASSWORD` = le token.
4. Lancer le workflow `daily-pipeline` (Actions > Run workflow) avec la tâche `retrain`, puis `backtest`.

Les expériences déjà calculées l'ont été avec un MLflow local (`registry: local` dans
`artifacts/champion.json`) ; la numérotation des versions repart de 1 sur DagsHub.

### Streamlit Community Cloud
share.streamlit.io > Create app > dépôt `AizG237/deeplearning_neural_prophet`, branche `main`, fichier
`app/streamlit_app.py`, Python 3.11. Les calculs lourds tournent dans GitHub Actions, qui commite
`data/` et `artifacts/` chaque soir : l'application se met à jour seule.

## Reproductibilité
- Versions figées par `uv.lock` (torch 2.5.1 CPU, NeuralProphet 0.9.0, transformers 4.x, MLflow 2.22).
- Données figées dans `data/raw/prices.csv` ; chaque run MLflow porte l'empreinte des données et le commit.
- Graines fixées ; un NeuralProphet (spécification, coupure) est reconstruit à l'identique, ce qui permet
  de le servir depuis MLflow sans désérialiser torch (le notebook initial désactivait la protection
  `weights_only` de `torch.load`).
- Le notebook de correction de la PR #2 a été retiré : il lisait les prévisions de NeuralProphet sur la
  dernière ligne de `predict`, où seule `yhat5` est renseignée. Le package utilise `predict(raw=True)`.

Projet pédagogique : aucune recommandation d'investissement.
