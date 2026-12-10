"""CNN des formes de visage : chargement, prédiction, refus hors domaine, Grad-CAM, page de l'application."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("safetensors")
torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT / "cnn_face_shape"


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("cnn_app_test", CNN / "app_streamlit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pack(app):
    return app.charger_modele()


def _image(path):
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def test_modele_et_metadonnees(pack):
    meta = pack["meta"]
    assert len(meta["classes"]["noms_fr"]) == 5
    assert 0 < pack["ood"]["temperature"] < 5
    assert meta["metriques"]["validation"]["accuracy"] > 0.2  # au-dessus du hasard (5 classes)


def test_prediction_sur_un_visage(app, pack):
    img160, _ = app.preparer(_image(CNN / "donnees" / "external-test" / "square" / "img_no_401.jpg"))
    assert img160.shape == (160, 160, 3) and img160.dtype == np.uint8
    res = app.analyser(pack, img160)
    for p in (res["p_brute"], res["p_cal"]):
        assert p.shape == (5,) and np.isclose(p.sum(), 1.0)
    assert 0 <= res["classe"] < 5 and res["distance"] >= 0


@pytest.mark.parametrize("nom", ["bruit.jpg", "damier.jpg", "degrade.jpg", "dessin_paysage.jpg", "uni.jpg",
                                 "visage_melange.jpg"])
def test_refus_hors_domaine(app, pack, nom):
    img160, _ = app.preparer(_image(CNN / "hors-domaine" / nom))
    assert app.analyser(pack, img160)["hors_domaine"]


def test_grad_cam(app, pack):
    img160, _ = app.preparer(_image(CNN / "donnees" / "external-test" / "round" / "img_no_301.jpg"))
    res = app.analyser(pack, img160)
    carte = pack["modele"].grad_cam(res["x"], res["classe"])
    assert carte.shape == (160, 160) and 0 <= carte.min() and carte.max() <= 1


def test_page_application():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=300).run()
    assert not at.exception
    at.switch_page("cnn_page.py").run()
    assert not at.exception
    next(r for r in at.radio if r.label == "D'où vient la photo ?").set_value("Prendre un exemple du projet").run()
    assert not at.exception and (at.success or at.error)
    sys.modules.pop("cnn_face_shape_app", None)
