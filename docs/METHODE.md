## Méthode

### Le modèle : NeuralProphet (AR-Net)
NeuralProphet combine les composantes de Prophet (tendance, saisonnalités) et un réseau
autorégressif, **AR-Net** : un perceptron multicouche qui reçoit les `n_lags` dernières valeurs
(et, en option, les valeurs passées de régresseurs) et sort directement les `n_forecasts` pas futurs.

Choix de conception, chacun testé dans l'étude d'ablation (onglet 4) :

| Choix | Pourquoi | Alternative testée |
|---|---|---|
| Cible : **log-rendement** | le log-cours n'est pas stationnaire (ADF p ≈ 0,98) ; un réseau extrapole mal un niveau jamais vu | cours en niveau, comme le notebook initial (`np_level`) |
| Ni tendance ni saisonnalité | sans objet sur des rendements | `np_level` les conserve |
| Pas de jours fériés imputés | le pas de temps est la séance de bourse | `np_level` les impute (fréquence « B ») |
| Hyperparamètres par **Optuna** (TPE) | choix sur une fenêtre de validation **antérieure** au test | configuration initiale (`np_default`) |
| **Ensemble de graines** | l'écart entre graines est du même ordre que l'écart au naïf | graine unique (`np`) |
| Sous-jacents retardés (PEP, XLP, S&P 500, VIX) | corrélés à KO le même jour ; seul leur passé est utilisable | sans (`np`) |
| Early stopping | sur les 15 % finaux de l'entraînement | |
| Perte MAE | robuste aux queues épaisses (kurtosis en excès ≈ 9) | |

### L'incertitude : prédiction conforme
Après l'entraînement, les erreurs absolues du rendement cumulé sur la fenêtre de validation donnent,
pour chaque horizon h, le quantile corrigé `ceil((n+1)(1-α))/n`. C'est la demi-largeur de
l'intervalle (split conformal). Sous échangeabilité, il garantit une couverture d'au moins 1 - α,
quel que soit le modèle. Les rendements ne sont pas parfaitement échangeables (grappes de
volatilité) : la couverture réelle est donc **mesurée** en backtest, et comparée aux intervalles
issus de modèles de volatilité (EWMA, GARCH, GJR-t, HAR).

Mesure faite, le conforme statique sous-couvre (86 % au lieu de 90 %) : la volatilité de la période de
test n'est pas celle de la validation. D'où l'**inférence conforme adaptative** (ACI, Gibbs & Candès,
2021, sous forme de suivi de quantile, Angelopoulos, Candès & Tibshirani, 2023) : la demi-largeur est
multipliée par exp(s), et s augmente de γ(1 - α) après chaque échéance manquée, diminue de γα sinon.
Une prévision à h séances n'est connue que h séances plus tard : la mise à jour respecte ce délai.
Le pas γ = 0,05 est fixé a priori. En production, s est calculé à partir des prévisions réellement
publiées et arrivées à échéance dans le registre.

### Le protocole d'évaluation
- **Trois périodes disjointes** : entraînement, validation (Optuna, early stopping, calibration
  conforme), test (5 fenêtres de 120 séances, jamais utilisées pour un choix).
- **Backtest glissant** : à chaque séance de test, le modèle ne voit que le passé ; NeuralProphet est
  ré-entraîné toutes les 40 séances et conditionne toujours sur les derniers cours.
- **Métriques** : MASE (erreur / erreur du naïf ; sous 1, le modèle bat « demain = aujourd'hui »),
  MAE, RMSE, exactitude directionnelle, couverture, score d'intervalle, QLIKE.
- **Tests** : Diebold-Mariano (correction de Harvey-Leybourne-Newbold, autocorrélation des prévisions
  chevauchantes) ; Kupiec et Christoffersen pour la VaR.
- **Références** : naïf, marche aléatoire avec dérive, moyenne mobile.
- **Autres architectures entraînées sur KO** (neuralforecast) : LSTM (récurrent), N-HiTS (MLP
  hiérarchique, descendant de N-BEATS), PatchTST et TFT (Transformers ; TFT aussi avec les sous-jacents),
  DLinear (linéaire, garde-fou de Zeng et al., 2023). Même cible, même perte (MAE), même early stopping,
  même rythme de ré-entraînement (40 séances) que NeuralProphet ; hyperparamètres par Optuna (10 essais)
  sur la même fenêtre de validation.
- **Modèles fondation en zero-shot** (aucun entraînement sur KO, contexte de 512 séances, médiane) :
  Chronos-Bolt (2024), Chronos-2 (2025, aussi avec les sous-jacents en covariables), TimesFM 2.5 (Google),
  TiRex (NX-AI, xLSTM). Les approches fondées sur un LLM (Time-LLM, GPT4TS) sont écartées : coûteuses,
  et retirer le LLM ne dégrade pas leurs résultats (Tan et al., NeurIPS 2024).
- **Volatilité** : un LSTM sur la log-variance réalisée (Garman-Klass, perte MSE, correction de biais
  log-normale) est comparé à HAR-RV et GARCH en QLIKE.

### Le service
Chaque soir de bourse, GitHub Actions télécharge les cours, évalue les prévisions échues, ré-entraîne
le vendredi (contrôle champion / challenger entre variantes de NeuralProphet, test de Diebold-Mariano)
et publie la prévision. L'application Streamlit lit ces résultats. Tout est tracé dans MLflow (DagsHub) :
paramètres, métriques par horizon, empreinte des données, commit, et le modèle dans le Model Registry
(alias `champion`). Le naïf reste une référence surveillée : une alerte se déclenche s'il bat
significativement NeuralProphet.

### Limites
- Une action très liquide est proche d'une marche aléatoire : la moyenne des rendements est peu
  prévisible, quel que soit le modèle. Le résultat négatif sur la moyenne est un résultat.
- 15 essais Optuna : budget limité par le temps de calcul (CPU). `ko tune --trials 50` l'étend.
- Le meilleur essai Optuna (MASE de validation 1,017) doit une partie de son score à sa graine :
  sur 5 graines, la même configuration donne 1,058 en moyenne. Choisir des hyperparamètres sur une
  seule graine est optimiste ; l'ensemble de graines (`np_ens`) et l'évaluation sur un test jamais
  utilisé corrigent ce biais.
- ACI garantit la couverture en moyenne sur le long terme, pas à chaque instant : après un choc de
  volatilité, quelques échéances sont manquées avant que l'intervalle s'élargisse.
- Projet pédagogique : aucune recommandation d'investissement.
