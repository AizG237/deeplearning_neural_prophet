# CNN de base pour les formes de visage (PyTorch, entraîné depuis zéro).
# Définition autonome : l'application charge les poids depuis model.safetensors.
import torch
import torch.nn as nn
import torch.nn.functional as F


def _bloc(entree, sortie, stride=1):
    return nn.Sequential(
        nn.Conv2d(entree, sortie, kernel_size=3, padding=1, stride=stride),
        nn.BatchNorm2d(sortie),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(2),
        nn.Dropout(0.10),
    )


class FaceCNNBase(nn.Module):
    def __init__(self, moyenne, ecart):
        super().__init__()
        self.register_buffer("moyenne", torch.as_tensor(moyenne, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("ecart", torch.as_tensor(ecart, dtype=torch.float32).view(1, 3, 1, 1))
        self.bloc1 = _bloc(3, 16, stride=2)
        self.bloc2 = _bloc(16, 32)
        self.bloc3 = _bloc(32, 64)
        self.bloc4 = _bloc(64, 128)
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.tete_cachee = nn.Sequential(nn.Flatten(), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.30))
        self.sortie = nn.Linear(128, 5)

    def _carte(self, image):
        x = (image - self.moyenne) / self.ecart
        x = self.bloc1(x); x = self.bloc2(x); x = self.bloc3(x); x = self.bloc4(x)
        return x

    def embedding(self, image):
        return self.tete_cachee(self.pooling(self._carte(image)))

    def forward(self, image):
        return self.sortie(self.embedding(image))

    def grad_cam(self, image, classe):
        # image : tenseur [0,1] de forme (1, 3, H, L) ; rend une carte (H, L) entre 0 et 1
        garde = {}
        def crochet(module, entree, sortie):
            sortie.retain_grad(); garde["carte"] = sortie
        h = self.bloc4[0].register_forward_hook(crochet)
        try:
            self.zero_grad()
            score = self(image)[0, classe]
            score.backward()
            poids = garde["carte"].grad.mean(dim=(2, 3), keepdim=True)
            chaleur = F.relu((poids * garde["carte"]).sum(dim=1, keepdim=True))
            chaleur = F.interpolate(chaleur, size=image.shape[2:], mode="bilinear", align_corners=False)[0, 0]
            chaleur = chaleur.detach().numpy()
            return (chaleur - chaleur.min()) / (chaleur.max() - chaleur.min() + 1e-8)
        finally:
            h.remove()


def construire_modele(moyenne=None, ecart=None):
    if moyenne is None:
        moyenne = [0.485, 0.456, 0.406]
    if ecart is None:
        ecart = [0.229, 0.224, 0.225]
    return FaceCNNBase(moyenne, ecart)
