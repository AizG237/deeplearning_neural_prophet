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
- L'application sert aussi un second modèle du projet : un **CNN de formes de visage** (voir « L'application Streamlit »)

## Résultats

### 1. Ce que disent les données (`ko eda`)

| Constat | Mesure | Conséquence pour le modèle |
|---|---|---|
| Le log-cours n'est pas stationnaire | ADF p = 0,98 ; KPSS p = 0,01 | modéliser les log-rendements (ADF p < 1e-29) |
| Queues épaisses, asymétrie négative | kurtosis en excès 9,4 ; asymétrie -0,70 ; Jarque-Bera p ≈ 0 | perte MAE ; intervalles non gaussiens (conformes) |
| Faible mémoire de la moyenne | Ljung-Box (10 retards) p ≈ 2e-9, mais ACF très faibles | un AR-Net peut exploiter un signal, s'il existe hors échantillon |
| Volatilité en grappes | Ljung-Box sur r² p ≈ 0 | intervalles adaptatifs (ACI) ; GARCH en complément |

### 2. Étude principale : NeuralProphet contre références, autres architectures et modèles fondation (`ko backtest`)

Backtest glissant du 17/07/2024 au 04/12/2026 : 596 origines, 5 fenêtres de 120 séances, aucune donnée
future. Les réseaux (NeuralProphet et neuralforecast) sont ré-entraînés toutes les 40 séances, avec des
hyperparamètres choisis par Optuna sur la même fenêtre de validation, antérieure au test. MASE = erreur /
erreur du naïf (sous 1 : meilleur que « demain = aujourd'hui »), moyenne des horizons 1 à 5.

| Modèle | Famille | MASE | Exactitude directionnelle | Écart au naïf (DM, bilatéral) |
|---|---|---|---|---|
| Marche aléatoire avec dérive | référence | 0,997 | 53 % | p = 0,55 |
| **Naïf** (référence) | référence | 1,000 | – | – |
| Chronos-2 | fondation (zero-shot) | 1,001 | 50 % | p = 0,91 |
| Chronos-Bolt | fondation (zero-shot) | 1,004 | 51 % | p = 0,49 |
| TimesFM 2.5 | fondation (zero-shot) | 1,005 | 51 % | p = 0,64 |
| Chronos-2 + sous-jacents | fondation (zero-shot) | 1,007 | 50 % | p = 0,41 |
| NeuralProphet + sous-jacents | AR-Net | 1,013 | 53 % | p = 0,32 |
| **NeuralProphet, ensemble de 5 graines** | AR-Net | 1,014 | 50 % | p = 0,24 |
| TiRex | fondation (zero-shot, xLSTM) | 1,015 | 49 % | p = 0,18 |
| **NeuralProphet réglé** (modèle servi) | AR-Net | 1,021 | 49 % | p = 0,14 |
| LSTM | récurrent | 1,035 | 49 % | **p = 0,029 (pire)** |
| PatchTST | Transformer | 1,056 | 51 % | **p = 0,040 (pire)** |
| NeuralProphet non réglé | AR-Net | 1,058 | 52 % | **p = 0,029 (pire)** |
| TFT | Transformer | 1,086 | 48 % | **p = 0,0002 (pire)** |
| N-HiTS | MLP | 1,097 | 52 % | **p = 0,002 (pire)** |
| NeuralProphet sur le cours en niveau (notebook initial) | AR-Net | 1,111 | 49 % | **p = 0,0001 (pire)** |
| DLinear | linéaire | 1,111 | 47 % | **p < 0,0001 (pire)** |
| TFT + sous-jacents | Transformer | 1,148 | 47 % | **p < 0,0001 (pire)** |

**Étude d'ablation** (Diebold-Mariano unilatéral, p < 0,05 : le premier est significativement meilleur) :

| Comparaison | p |
|---|---|
| Log-rendements plutôt que cours en niveau | **0,007** |
| Hyperparamètres Optuna plutôt que configuration initiale | **0,048** |
| Ensemble de graines plutôt que graine unique | 0,20 |
| NeuralProphet avec sous-jacents plutôt que sans | 0,24 |
| NeuralProphet plutôt que LSTM / PatchTST | 0,20 / 0,08 |
| NeuralProphet plutôt que N-HiTS / TFT / DLinear | **0,006 / 0,003 / < 0,0001** |
| NeuralProphet plutôt que Chronos-Bolt / Chronos-2 / TimesFM 2.5 / TiRex | 0,87 / 0,94 / 0,85 / 0,65 (équivalents) |
| TFT avec sous-jacents plutôt que sans | 0,98 (sans est meilleur, bilatéral p = 0,03) |
| Chronos-2 avec sous-jacents plutôt que sans | 0,96 (équivalents, bilatéral p = 0,09) |
| Chronos-2 plutôt que Chronos-Bolt | 0,30 |
| NeuralProphet plutôt que marche aléatoire avec dérive | 0,98 (la dérive est meilleure, bilatéral p = 0,04) |

Lecture :
- **Aucune architecture ne bat le naïf**, ni MLP (N-HiTS), ni récurrente (LSTM), ni Transformer (PatchTST,
  TFT), ni linéaire (DLinear), ni les modèles fondation de 2025 (Chronos-2, TimesFM 2.5, TiRex). La
  conclusion ne tient donc pas à NeuralProphet : le rendement moyen d'une action très liquide est quasi
  imprévisible à 1-5 séances. L'autocorrélation détectée sur tout l'historique (Ljung-Box) ne se traduit
  pas en gain hors échantillon.
- **Plus le réseau est flexible, plus il perd** : entraînés sur une seule série bruitée, LSTM, PatchTST,
  TFT, N-HiTS et DLinear sont significativement pires que le naïf, alors que NeuralProphet (AR-Net
  régularisé, `ar_reg`) et les modèles fondation, qui prévoient des rendements proches de zéro, restent à
  son niveau. NeuralProphet bat significativement N-HiTS, TFT et DLinear.
- **Les choix de conception comptent** : passer des cours aux rendements puis régler le réseau fait passer
  NeuralProphet de « significativement pire que le naïf » (approche du notebook initial) à « au niveau du
  naïf ».
- **Les sous-jacents n'aident pas**, quelle que soit l'architecture : sans effet sur NeuralProphet et
  Chronos-2, nuisibles pour TFT (plus de variables, plus de sur-apprentissage).
- **Écart de validation à test** : les MASE de validation des réseaux neuralforecast étaient déjà au-dessus
  de 1 (1,05 à 1,16, voir `artifacts/tuning/best_*.json`) ; le test le confirme.
- **La graine compte autant que le réglage** : le meilleur essai Optuna de NeuralProphet (MASE de
  validation 1,017) donne 1,058 ± 0,038 sur 5 graines. D'où l'ensemble de graines, et un test jamais
  utilisé pour un choix. Le chiffre de NeuralProphet réglé (1,021) varie d'un recalcul à l'autre dans
  cette marge.

### 3. Incertitude : la prévision conforme adaptative tient ses promesses

| Intervalle à 90 % autour de NeuralProphet | Couverture | VaR 95 % à 1 jour : dépassements | Kupiec p | Christoffersen p |
|---|---|---|---|---|
| **Conforme adaptatif (ACI)**, en production | **89,7 %** | 4,5 % | 0,59 | 0,83 |
| Conforme statique | 85,5 % | 5,5 % | 0,55 | 0,48 |
| GARCH(1,1) (complément) | 89,4 % | 4,7 % | 0,73 | 0,10 |
| EWMA (complément) | 89,0 % | 4,7 % | 0,73 | 0,10 |

Le conforme statique sous-couvre, car la volatilité du test n'est pas celle de la validation. ACI
corrige la largeur en ligne (pas γ = 0,05 fixé a priori ; de 0,01 à 0,1, la couverture reste entre 88 et
90 %). GARCH fait aussi bien sur la couverture et mieux en QLIKE : le contrôle de promotion choisit entre
les deux sur les 26 dernières semaines.

**Un réseau sur la volatilité ?** Un LSTM sur la log-variance réalisée (Garman-Klass), réglé par Optuna
sur la QLIKE de validation, ne fait pas mieux que les modèles économétriques : QLIKE -7,057 contre -7,081
pour GARCH(1,1) et -7,059 pour HAR-RV (écarts non significatifs, DM p = 0,28 et 0,89). Ses intervalles
sont trop larges (couverture 92 %, 2,7 % de dépassements de VaR au lieu de 5 %, Kupiec p = 0,005). Sur
600 séances, GARCH(1,1), avec 3 paramètres, reste la référence à battre.

### 4. Compléments : réentraînement (simulation 2019-2026, `ko replay`)

Sur la volatilité, réentraîner GJR-t bat le modèle figé (DM p = 0,022), hebdomadaire et mensuel sont
équivalents (p = 0,31), et la sélection automatique champion / challenger bat l'EWMA seule (p = 0,009).
Un modèle jamais réentraîné voit sa VaR se dégrader (5,9 % de dépassements au lieu de 5 %).

## L'application Streamlit

`app/streamlit_app.py` : deux pages, au choix dans la barre latérale.

### Page « Coca-Cola : prévision NeuralProphet » (`app/ko_page.py`), sept onglets :
1. **Analyse du cours** : cours, volatilité glissante, distribution, ACF, tests de stationnarité, sous-jacents ;
2. **Prévision NeuralProphet** : 5 prochaines séances avec intervalle ACI, comparée au naïf ;
3. **Dans le modèle** : hyperparamètres, courbes d'apprentissage, saillance des retards, importance des
   sous-jacents, essais Optuna, sensibilité à la graine, prévisions de validation ;
4. **Évaluation** : MASE par horizon, ablation, intervalles, stabilité par fenêtre ;
5. **Suivi et réentraînement** : prévisions live contre cours réalisés, dérive, historique des champions ;
6. **Compléments : volatilité** : GARCH & co, simulation des politiques de réentraînement ;
7. **Méthode**.

Cette page ne fait que lire `data/` et `artifacts/` : NeuralProphet n'est pas installé sur Streamlit Cloud.

### Page « Formes de visage : CNN » (`app/cnn_page.py`)
Un CNN PyTorch entraîné depuis zéro (4 blocs convolutifs, 5 formes : cœur, oblong, ovale, rond, carré),
issu du notebook [cnn_face_shape/cnn_face_shape_pytorch.ipynb](cnn_face_shape/cnn_face_shape_pytorch.ipynb)
(branche `yannick`). On dépose une photo ou on choisit un exemple ; l'application :
- détecte et recadre le visage (YuNet, OpenCV), puis le ramène en 160 × 160 comme à l'entraînement ;
- donne les probabilités corrigées par une température calculée en validation ;
- **refuse de répondre** si la photo est trop loin des données d'entraînement (distance de Mahalanobis
  sur l'embedding, ou confiance trop basse ; seuils fixés en validation). Les 6 images fabriquées hors
  domaine sont toutes refusées ;
- affiche la carte **Grad-CAM** de la décision, et les résultats : exactitude 0,619 en validation, 0,596
  sur le test interne, 0,372 sur le test externe (autre jeu de photos). Le transfert depuis MobileNetV2
  a été essayé puis écarté (0,511 en validation).

Les poids (`cnn_face_shape/outputs/baseline/model.safetensors`, 0,5 Mo) sont versionnés. Le dépôt ne
garde qu'un exemple par forme des jeux de test externes ; les jeux complets (943 photos, 120 Mo) restent
sur la branche `yannick`.

`app/requirements.txt` : streamlit, pandas, numpy, plotly, et pour le CNN torch (CPU), safetensors,
OpenCV headless et Pillow.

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
app/streamlit_app.py       application : navigation entre les deux pages
app/ko_page.py             page Coca-Cola (NeuralProphet)
app/cnn_page.py            page Formes de visage (charge cnn_face_shape/app_streamlit.py)
cnn_face_shape/            projet CNN : notebook, modèle (outputs/baseline/), détecteur YuNet, exemples
tests/                     tests (pas de fuite temporelle, métriques, NeuralProphet, neuralforecast, conforme, ACI, CNN)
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
