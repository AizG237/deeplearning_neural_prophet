# CNN de base, formes de visage (PyTorch)

CNN entraîné depuis zéro : 4 blocs Conv/BatchNorm/ReLU/MaxPool (16/32/64/128), pooling global,
Dense(128), sortie 5 classes (Cœur, Oblong, Ovale, Rond, Carré). Entrée : photo préparée 160x160 en [0,1] NCHW ;
la normalisation du train est dans le modèle (buffers `moyenne`/`ecart`).

## Chargement

```python
import sys; sys.path.insert(0, ".")
from safetensors.torch import load_file
from modele_pytorch import construire_modele
m = construire_modele()
m.load_state_dict(load_file("model.safetensors")); m.eval()
logits = m(x)          # x float32 [0,1] NCHW -> (1, 5)
```

Probabilités brutes : `softmax(logits)`. Probabilités corrigées : `softmax(logits / T)` avec
T = 0.9035 (metadata.json). Hors domaine : distance de Mahalanobis sur
`m.embedding(x)` et confiance corrigée, seuils dans `ood_params.npz`.

Validation : exactitude 0.619, F1 macro 0.617.
Test interne : 0.596 / F1 0.591.
Test externe : 0.372 / F1 0.367.
