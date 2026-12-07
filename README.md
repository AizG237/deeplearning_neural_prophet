# Formes de visage et cours de Coca-Cola

Deux projets de Deep Learning réunis dans une seule application Streamlit :
un CNN qui reconnaît la forme d'un visage sur une photo, et NeuralProphet qui
prolonge le cours de l'action Coca-Cola sur vingt séances. Les deux modèles
tournent sous PyTorch.

## Lancer l'application

```bash
streamlit run app_streamlit.py
```

L'application s'ouvre sur `http://localhost:8501`. La liste déroulante en haut
de la page permet de passer d'un projet à l'autre. Le modèle de l'autre page
n'est chargé que lorsqu'on l'ouvre.

## Préparer l'environnement

Python 3.11 est recommandé : Streamlit 1.68 demande au moins 3.11 et
NeuralProphet 0.9 ne va pas au-delà de 3.12.

```bash
python -m venv .venv
```

Sous Windows :

```powershell
.venv\Scripts\activate
```

Sous macOS ou Linux :

```bash
source .venv/bin/activate
```

Puis :

```bash
pip install -r requirements.txt
```

`requirements.txt` pointe vers l'index CPU de PyTorch. On évite ainsi les
bibliothèques CUDA, inutiles ici et beaucoup plus lourdes.

## Contenu du dépôt

```text
app_streamlit.py                          point d'entrée, choix entre les deux pages
requirements.txt                          dépendances de l'application
packages.txt                              paquets système (libgomp1 pour PyTorch)
tester_application.py                     test de fumée des deux pages, sans navigateur
.streamlit/config.toml                    thème Streamlit

CNN Face Shape/
  app_streamlit.py                        page du CNN facial
  cnn_face_shape_pytorch.ipynb             entraînement du CNN
  face_detection_yunet_2023mar.onnx        détection de visage
  outputs/baseline/                       modèle retenu, métriques, figures
  donnees/external-test/                  test externe (Pasupa et al.)
  donnees/external-test-minhquang/         second test externe
  hors-domaine/                           images fabriquées pour tester le refus

cout d'action de COCAL NEURAL PROPHET/
  Cours de l'action COCA COLA NEURAL PROPHET/
    01_analyse_statistique_preprocessing_KO_NeuralProphet.ipynb
    02_modele_NeuralProphet_KO_prediction_20jours.ipynb
    app_streamlit.py                      page Coca-Cola
    sorties/modeles/                      modèles NeuralProphet et configuration
    sorties/rapports/                     prévisions et évaluation
    sorties/figures/                      figures affichées par l'application
    donnees/                              cours brut et série prête pour le modèle
```

## Déployer sur Streamlit Community Cloud

1. Créer un dépôt sur GitHub et y pousser ce dossier.
2. Aller sur [share.streamlit.io](https://share.streamlit.io) et se connecter
   avec le compte GitHub.
3. Cliquer sur **New app** (ou **Create app**).
4. Choisir le dépôt, la branche et le fichier principal : `app_streamlit.py`.
5. Ouvrir **Advanced settings** et choisir **Python 3.11**. Si 3.11 n'est
   plus proposé, 3.12 convient aussi ; éviter 3.13 et les versions suivantes,
   que NeuralProphet 0.9 ne connaît pas.
6. Laisser le champ des secrets vide : l'application n'en utilise aucun.
7. Cliquer sur **Deploy**.

Streamlit Cloud lit `requirements.txt` à la racine du dépôt, installe les
dépendances, puis lance `app_streamlit.py`. `packages.txt` (à la racine)
installe `libgomp1`, la bibliothèque OpenMP dont PyTorch a besoin sur
l'infrastructure Linux de Streamlit Cloud. Aucun réglage supplémentaire
n'est nécessaire.

Avant de pousser, on peut vérifier les deux pages sans navigateur :

```bash
python tester_application.py
```

Le premier déploiement prend quelques minutes, pas quelques secondes :
PyTorch reste une grosse dépendance, même en version CPU. Une fois le build
terminé, l'application démarre en quelques secondes et les redémarrages
suivants sont plus rapides, car Streamlit Cloud garde les paquets en cache.

### Si le build échoue

Les logs de déploiement indiquent la cause. Les cas les plus fréquents :

| Message | Cause | Solution |
|---|---|---|
| `No matching distribution found for torch==2.15.0+cpu` | L'index CPU de PyTorch n'a pas été lu | Vérifier que la ligne `--extra-index-url https://download.pytorch.org/whl/cpu` est bien en tête de `requirements.txt` |
| Conflit autour de `numpy` | Une autre version de numpy a été imposée | Garder `numpy==1.26.4` : NeuralProphet 0.9 exige numpy < 2 |
| `ImportError: libGL.so.1` | OpenCV complet au lieu de la version headless | Garder `opencv-python-headless`, ne pas installer `opencv-python` |
| Version de Python refusée | Python trop ancien ou trop récent | Choisir Python 3.11 dans les réglages avancés |

## Ce qui n'est pas versionné

Ces fichiers restent sur la machine et sont exclus par `.gitignore`. Ils se
recréent en relançant les notebooks si besoin.

- `CNN Face Shape/donnees/primary_hf/` : le jeu Kaggle complet, environ 700 Mo
  (entraînement et test interne). Seul le test externe est dans le dépôt.
- `CNN Face Shape/outputs/tensors/` : tenseurs intermédiaires du notebook,
  environ 300 Mo.
- `journaux_entrainement/` et `lightning_logs/` : journaux TensorBoard.
- `__pycache__/` et les fichiers `.pyc`.

Le dépôt reste ainsi sous la limite de GitHub : aucun fichier ne dépasse
100 Mo et l'ensemble pèse moins de 150 Mo.

## Les modèles présents dans le dépôt

Les modèles utilisés par l'application sont versionnés, sinon elle ne
pourrait pas tourner sur Streamlit Cloud.

- CNN facial : `outputs/baseline/model.safetensors` (poids),
  `metadata.json` (métriques et réglages), `ood_params.npz` (seuils de refus),
  `modele_pytorch.py` (architecture).
- NeuralProphet : `KO_NeuralProphet_modele_final.np` (objet complet),
  `KO_NeuralProphet_modele_final_checkpoint.pt` et
  `config_modele_final.json`.

Le transfert learning a été essayé puis écarté : sur ce jeu de photos, le CNN
entraîné depuis zéro fait mieux (exactitude 0,619 en validation contre 0,511
pour le transfert). L'application n'utilise que le CNN de base.

## Données et limites

Le test externe vient du jeu Pasupa et al. et d'un second jeu de photos
externe. Une partie des photos externes ressemble à celles du jeu Kaggle, donc
les scores du test externe restent prudents. Les métriques affichées dans
l'application sont celles enregistrées dans les fichiers `metadata.json` et
`config_modele_final.json` des projets.
