# Comparaison des deux modèles (chiffres du notebook)

| | Validation | Test interne (Kaggle testing_set) | Test externe (Pasupa et al.) |
|---|---|---|---|
| CNN de base, exactitude | 0.619 | 0.596 | 0.372 |
| CNN de base, F1 macro | 0.617 | 0.591 | 0.367 |
| Transfert (mobilenetv2), exactitude | 0.511 | 0.484 | 0.312 |
| Transfert (mobilenetv2), F1 macro | 0.508 | 0.480 | 0.308 |

- Températures (validation) : base T=0.903, transfert T=1.071.
- ECE test externe avant/après correction : base 0.170 -> 0.194 ;
  transfert 0.175 -> 0.159.
- Pire corruption (validation modifiée) : base « niveaux_de_gris » acc=0.490 ;
  transfert « bruit_gaussien_s15 » acc=0.398.
- Photos acceptées par les deux contrôles hors domaine (test externe) : base 0.861, transfert 0.858.
- Images fabriquées hors domaine refusées : base 6/6 ;
  transfert 2/6.
- Rechargement safetensors, écart max : base 0.0e+00, transfert 0.0e+00.
- Parité ONNX vs PyTorch, écart max : base 5.1e-07, transfert 3.1e-06.

Détail complet (par classe, matrices, robustesse) : comparaison_modeles.csv et les metadata.json de chaque dossier.
