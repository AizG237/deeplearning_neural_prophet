# -*- coding: utf-8 -*-
"""Formes de visage : application de prédiction.

Le modèle PyTorch affiché ici a été entraîné dans
cnn_face_shape_pytorch.ipynb et sauvegardé dans outputs/baseline/.

La photo suit le même chemin que pendant l'entraînement : recadrage du visage
avec YuNet si un visage est détecté (repli : photo entière en letterbox), puis
160 x 160.

Ensuite l'application corrige les probabilités avec la température calculée
en validation, et elle vérifie que la photo ressemble à celles de
l'entraînement (distance de Mahalanobis sur l'embedding, confiance corrigée).
Si l'un des deux contrôles échoue, elle refuse de donner une forme plutôt que
d'en inventer une.

Lancement :
    streamlit run app_streamlit.py
"""
import importlib.util
import io
import json
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ICI = os.path.dirname(os.path.abspath(__file__))
SORTIE = os.path.join(ICI, "outputs")
DOSSIER_MODELE = os.path.join(SORTIE, "baseline")
TAILLE = 160

# ------------------------------------------------------------------ modèle
@st.cache_resource(show_spinner="Chargement du modèle...")
def charger_modele():
    from safetensors.torch import load_file

    with open(os.path.join(DOSSIER_MODELE, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    z = np.load(os.path.join(DOSSIER_MODELE, "ood_params.npz"))
    ood = dict(
        centroides=z["centroides"].astype(np.float64),
        precision=z["precision"].astype(np.float64),
        seuil_maha=float(z["seuil_distance_mahalanobis"]),
        seuil_conf=float(z["seuil_confiance"]),
        temperature=float(z["temperature"]),
    )
    spec = importlib.util.spec_from_file_location(
        "modele_app_visage", os.path.join(DOSSIER_MODELE, "modele_pytorch.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    modele = module.construire_modele()
    modele.load_state_dict(load_file(os.path.join(DOSSIER_MODELE, "model.safetensors")))
    modele.eval()
    return dict(modele=modele, meta=meta, ood=ood, dossier=DOSSIER_MODELE)


# ------------------------------------------------------------------ préparation de la photo
@st.cache_resource(show_spinner=False)
def charger_detecteur():
    chemin = os.path.join(ICI, "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(chemin):
        return None
    return cv2.FaceDetectorYN.create(chemin, "", (320, 320), 0.55, 0.3, 5000)


def lettre_boxe(im_rgb):
    h, l = im_rgb.shape[:2]
    e = min(TAILLE / l, TAILLE / h)
    nl, nh = max(1, round(l * e)), max(1, round(h * e))
    interpolation = cv2.INTER_AREA if e < 1 else cv2.INTER_CUBIC
    im = cv2.resize(im_rgb, (nl, nh), interpolation=interpolation)
    haut, gauche = (TAILLE - nh) // 2, (TAILLE - nl) // 2
    return np.pad(im, ((haut, TAILLE - nh - haut), (gauche, TAILLE - nl - gauche), (0, 0)),
                  mode="reflect").astype(np.uint8)


def preparer(im_rgb):
    """Même préparation que dans le notebook : recadrage visage, sinon letterbox."""
    detecteur = charger_detecteur()
    if detecteur is None:
        return lettre_boxe(im_rgb), False
    h, l = im_rgb.shape[:2]
    detecteur.setInputSize((l, h))
    _, visages = detecteur.detect(cv2.cvtColor(im_rgb, cv2.COLOR_RGB2BGR))
    if visages is None or len(visages) == 0:
        return lettre_boxe(im_rgb), False
    v = max(visages, key=lambda z: z[2] * z[3])
    x, y, lv, hv = float(v[0]), float(v[1]), float(v[2]), float(v[3])
    cote = max(1.45 * lv, 1.30 * hv)
    cx, cy = x + lv / 2.0, y + hv / 2.0 - 0.04 * cote
    x0, y0 = int(round(cx - cote / 2)), int(round(cy - cote / 2))
    x1, y1 = x0 + int(round(cote)), y0 + int(round(cote))
    pad_g, pad_h = max(0, -x0), max(0, -y0)
    pad_d, pad_b = max(0, x1 - l), max(0, y1 - h)
    if pad_g or pad_d or pad_h or pad_b:
        im_rgb = cv2.copyMakeBorder(im_rgb, pad_h, pad_b, pad_g, pad_d, cv2.BORDER_REFLECT_101)
        x0 += pad_g; x1 += pad_g; y0 += pad_h; y1 += pad_h
    recorte = im_rgb[y0:y1, x0:x1]
    interpolation = cv2.INTER_AREA if recorte.shape[0] > TAILLE else cv2.INTER_CUBIC
    return cv2.resize(recorte, (TAILLE, TAILLE), interpolation=interpolation).astype(np.uint8), True


# ------------------------------------------------------------------ calculs
def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def analyser(pack, img160):
    import torch

    modele = pack["modele"]
    ood = pack["ood"]
    x = torch.from_numpy(
        np.ascontiguousarray(img160.transpose(2, 0, 1)).astype(np.float32) / 255.0)[None]
    with torch.no_grad():
        logits = modele(x).numpy()
        emb = modele.embedding(x).numpy().astype(np.float64)
    p_brute = softmax(logits)[0]
    p_cal = softmax(logits / ood["temperature"])[0]
    distances = []
    for centre in ood["centroides"]:
        diff = emb[0] - centre
        distances.append(float(np.sqrt(max(diff @ ood["precision"] @ diff, 0.0))))
    d_min = min(distances)
    confiance = float(p_cal.max())
    hors = (d_min > ood["seuil_maha"]) or (confiance < ood["seuil_conf"])
    return dict(p_brute=p_brute, p_cal=p_cal, distance=d_min, confiance=confiance,
                hors_domaine=bool(hors), classe=int(p_cal.argmax()), x=x)


def exemples():
    """Photos déjà présentes dans le projet : test interne, test externe, hors domaine."""
    ex = []
    classes_en = ["heart", "oblong", "oval", "round", "square"]
    classes_fr = ["Cœur", "Oblong", "Ovale", "Rond", "Carré"]
    racine_tests = None
    for racine, dossiers, _ in os.walk(os.path.join(ICI, "donnees")):
        if "testing_set" in dossiers:
            racine_tests = os.path.join(racine, "testing_set")
            break
    if racine_tests:
        for en, fr in zip(classes_en, classes_fr):
            sous = [d for d in os.listdir(racine_tests)
                    if d.lower() == en and os.path.isdir(os.path.join(racine_tests, d))]
            if sous:
                fichiers = sorted(f for f in os.listdir(os.path.join(racine_tests, sous[0]))
                                  if f.lower().endswith((".jpg", ".jpeg", ".png")))
                if fichiers:
                    ex.append((f"Test interne Kaggle, {fr} (jamais vue en entraînement)",
                               os.path.join(racine_tests, sous[0], fichiers[0])))
    for en, fr in zip(classes_en, classes_fr):
        dossier = os.path.join(ICI, "donnees", "external-test", en)
        if os.path.isdir(dossier):
            fichiers = sorted(f for f in os.listdir(dossier)
                              if f.lower().endswith((".jpg", ".jpeg", ".png")))
            if fichiers:
                ex.append((f"Test externe (jeu Pasupa et al.), {fr}",
                           os.path.join(dossier, fichiers[0])))
    for en, fr in zip(classes_en, classes_fr):
        dossier = os.path.join(ICI, "donnees", "external-test-minhquang", en)
        if os.path.isdir(dossier):
            fichiers = sorted(f for f in os.listdir(dossier)
                              if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
            if fichiers:
                ex.append((f"Test externe (second jeu de photos), {fr}",
                           os.path.join(dossier, fichiers[0])))
    dossier_ood = os.path.join(ICI, "hors-domaine")
    if os.path.isdir(dossier_ood):
        for nom in sorted(os.listdir(dossier_ood)):
            if nom.lower().endswith((".jpg", ".jpeg", ".png")):
                ex.append((f"Image fabriquée hors domaine, {nom}",
                           os.path.join(dossier_ood, nom)))
    return ex


# ------------------------------------------------------------------ page
CSS_ENTETE = """
<style>
.entete-fono {
    background: #FFFFFF;
    border: 1px solid #E3E3E3;
    border-radius: 8px;
    padding: 20px 24px;
    margin: 0 0 18px;
}
.entete-fono h1, .entete-fono.compact h2 {
    margin: 0 0 9px;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-weight: 600;
    color: #1F1F1F;
}
.entete-fono h1 { font-size: clamp(1.4rem, 2.3vw, 1.8rem); line-height: 1.25; }
.entete-fono p {
    margin: 0;
    max-width: 80ch;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: .95rem;
    line-height: 1.6;
    color: #4A4A4A;
}
.entete-fono p + p { margin-top: 6px; }
.entete-fono .consigne {
    margin-top: 12px;
    font-size: .88rem;
    color: #6A6A6A;
}
.entete-fono.compact {
    padding: 12px 18px;
    margin-bottom: 14px;
}
.entete-fono.compact h2 { margin: 0 0 2px; font-size: 1.12rem; }
.entete-fono.compact p { font-size: .83rem; line-height: 1.5; color: #6A6A6A; }
</style>
"""


def entete_page(titre, texte, consigne=None, compact=False):
    if compact:
        bloc = (f'<div class="entete-fono compact"><h2>{titre}</h2>'
                f'<p>{texte}</p></div>')
    else:
        consigne_html = f'<p class="consigne">{consigne}</p>' if consigne else ""
        bloc = (f'<div class="entete-fono"><h1>{titre}</h1>'
                f'<p>{texte}</p>{consigne_html}</div>')
    st.markdown(CSS_ENTETE + bloc, unsafe_allow_html=True)


def afficher(entete=True):
    if entete:
        entete_page(
            "Quelle forme a ce visage ?",
            "Le modèle a été entraîné sur des photos de visages rangées en cinq "
            "formes. Déposez une photo de face : l'application la recadre, la "
            "prépare comme à l'entraînement, puis affiche la forme qu'elle "
            "retient. Si la photo ne ressemble pas à celles vues pendant "
            "l'entraînement, elle le dit au lieu de deviner.",
            consigne="Une photo de face suffit : le reste se règle dans l'onglet "
                     "Prédiction.",
        )
    else:
        entete_page(
            "Formes de visage",
            "Un CNN entraîné ici, sur cinq formes de visage.",
            compact=True,
        )

    if not os.path.exists(os.path.join(DOSSIER_MODELE, "metadata.json")):
        st.error("Modèle introuvable. Il faut d'abord exécuter le notebook "
                 "cnn_face_shape_pytorch.ipynb jusqu'au bout : les modèles "
                 "sauvegardés dans outputs/ n'existent pas encore.")
        st.stop()

    pack = charger_modele()
    meta = pack["meta"]
    ood = pack["ood"]
    classes_fr = meta["classes"]["noms_fr"]
    met = meta["metriques"]
    nom_modele = "CNN facial, entraîné depuis zéro"

    with st.sidebar:
        st.header("Modèle chargé")
        st.write(f"**{nom_modele}**")
        st.metric("Exactitude en validation",
                  f"{met['validation']['accuracy']:.3f}",
                  f"F1 macro {met['validation']['f1_macro']:.3f}")
        st.metric("Exactitude sur le test externe",
                  f"{met['test_externe']['accuracy']:.3f}",
                  f"F1 macro {met['test_externe']['f1_macro']:.3f}")
        st.metric("Exactitude sur le test interne",
                  f"{met['test_interne']['accuracy']:.3f}")
        st.write(f"Température (validation) : **{ood['temperature']:.3f}**")
        st.caption("Le test externe est un autre jeu de photos, jamais utilisé pour "
                   "choisir quoi que ce soit : c'est lui qui dit ce que le modèle "
                   "vaut sur des photos nouvelles, venues d'ailleurs.")

    onglet_pred, onglet_resultats, onglet_ood = st.tabs(
        ["Prédiction", "Résultats", "Quand le modèle refuse"])

    with onglet_pred:
        st.subheader("Photo à examiner")
        source = st.radio("D'où vient la photo ?",
                          ["Envoyer ma photo", "Prendre un exemple du projet"],
                          horizontal=True)
        image_pil = None
        if source == "Envoyer ma photo":
            verse = st.file_uploader("Photo JPG ou PNG, un visage de face de préférence",
                                     type=["jpg", "jpeg", "png"])
            if verse is not None:
                try:
                    image_pil = Image.open(io.BytesIO(verse.getvalue()))
                    image_pil.load()
                except Exception:
                    st.error("Cette photo n'a pas pu être lue (fichier abîmé ou tronqué). "
                             "Essayez avec une autre photo.")
                    image_pil = None
        else:
            ex = exemples()
            if not ex:
                st.info("Aucun exemple trouvé dans le projet pour le moment.")
            else:
                libelles = [nom for nom, _ in ex]
                choisi = st.selectbox("Exemple", libelles)
                image_pil = Image.open(dict(ex)[choisi])

        if image_pil is not None:
            img160, detecte = preparer(np.asarray(image_pil.convert("RGB")))
            res = analyser(pack, img160)
            p_cal, p_brute = res["p_cal"], res["p_brute"]
            forme = classes_fr[res["classe"]]

            c1, c2 = st.columns(2)
            with c1:
                st.image(image_pil, caption="Photo envoyée", width="stretch")
            with c2:
                st.image(img160,
                         caption=("Photo préparée pour le modèle : visage recadré, 160 x 160"
                                  if detecte else
                                  "Photo préparée pour le modèle : 160 x 160 (aucun visage "
                                  "détecté, la photo entière est gardée)"),
                         width=260)

            if res["hors_domaine"]:
                st.error(f"**Pas de forme affichée.** Cette photo ne ressemble pas assez à "
                         f"celles qui ont servi à entraîner le modèle. Distance de Mahalanobis : "
                         f"{res['distance']:.2f} (seuil {ood['seuil_maha']:.2f}) ; confiance "
                         f"après correction : {res['confiance']:.3f} (seuil {ood['seuil_conf']:.3f}). "
                         f"Je réponds seulement si les deux restent sous leur seuil.")
            else:
                st.success(f"**Forme retenue : {forme}**, avec une probabilité de "
                           f"{p_cal[res['classe']]:.1%} après correction "
                           f"(avant correction : {p_brute[res['classe']]:.1%}). "
                           f"La forme suivante est {classes_fr[int(np.argsort(p_cal)[-2])]} "
                           f"à {sorted(p_cal)[-2]:.1%}.")

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Confiance après correction", f"{res['confiance']:.3f}",
                         f"seuil : {ood['seuil_conf']:.3f}")
            col_b.metric("Distance de Mahalanobis", f"{res['distance']:.2f}",
                         f"seuil : {ood['seuil_maha']:.2f}")
            col_c.metric("Température utilisée", f"{ood['temperature']:.3f}")
            st.progress(min(res["distance"] / ood["seuil_maha"], 1.0),
                        text=f"Distance de Mahalanobis : {res['distance']:.2f} sur un seuil de "
                             f"{ood['seuil_maha']:.2f}. Au-delà, je n'affiche pas de forme.")
            st.progress(float(np.clip(res["confiance"], 0, 1)),
                        text=f"Confiance : {res['confiance']:.3f} (en dessous de "
                             f"{ood['seuil_conf']:.3f}, je n'affiche pas de forme non plus)")

            if not res["hors_domaine"]:
                st.write("**Les cinq formes, d'après le modèle :**")
                ordre = np.argsort(p_cal)[::-1]
                st.bar_chart(
                    pd.DataFrame(
                        {"probabilité": [float(p_cal[i]) for i in ordre]},
                        index=[classes_fr[i] for i in ordre]),
                    color="#2E7D6B",
                )

            with st.expander("Détail des calculs"):
                st.write(f"- Probabilités après correction de température (T = {ood['temperature']:.3f}, "
                         f"calculée en validation) : " +
                         ", ".join(f"{classes_fr[i]} {p_cal[i]:.1%}" for i in np.argsort(p_cal)[::-1]) + ".")
                st.write(f"- Distance de Mahalanobis : {res['distance']:.2f}, seuil de validation "
                         f"{ood['seuil_maha']:.2f} : {'refusée' if res['distance'] > ood['seuil_maha'] else 'acceptée'}.")
                st.write(f"- Confiance : {res['confiance']:.3f}, seuil de validation "
                         f"{ood['seuil_conf']:.3f} : {'refusée' if res['confiance'] < ood['seuil_conf'] else 'acceptée'}.")
                st.write("- Si l'un des deux contrôles échoue, je ne donne pas de forme.")
                st.write("Visage détecté et recadré : " + ("oui" if detecte else "non")
                         + ". Sans visage détecté, c'est la photo entière qui est préparée.")

            if not res["hors_domaine"] and st.button("Montrer la carte Grad-CAM"):
                try:
                    chaleur = pack["modele"].grad_cam(res["x"], res["classe"])
                    superpose = np.clip(
                        0.55 * img160 + 0.45 * cv2.applyColorMap(
                            (chaleur * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1],
                        0, 255).astype(np.uint8)
                    cc1, cc2 = st.columns(2)
                    cc1.image(img160, caption="Photo préparée (160 x 160)", width=260)
                    cc2.image(superpose,
                              caption="Carte Grad-CAM : les zones en rouge ont pesé le plus "
                                      "dans cette décision.",
                              width=260)
                except Exception as e:
                    st.error(f"Carte Grad-CAM impossible pour cette photo : {type(e).__name__} : {e}")
        else:
            st.info("Envoyez une photo, ou choisissez un exemple du projet.")

    with onglet_resultats:
        st.subheader(f"Résultats du modèle chargé ({nom_modele})")
        st.dataframe({
            "jeu de données": ["Validation (sert aux réglages)",
                               "Test interne, Kaggle testing_set",
                               "Test externe, jeu Pasupa et al."],
            "exactitude": [round(met[k]["accuracy"], 4) for k in
                           ["validation", "test_interne", "test_externe"]],
            "précision macro": [round(met[k]["precision_macro"], 4) for k in
                                ["validation", "test_interne", "test_externe"]],
            "rappel macro": [round(met[k]["recall_macro"], 4) for k in
                             ["validation", "test_interne", "test_externe"]],
            "F1 macro": [round(met[k]["f1_macro"], 4) for k in
                         ["validation", "test_interne", "test_externe"]],
            "AUC OvR macro": [round(met[k]["auc_ovr_macro"], 4) for k in
                              ["validation", "test_interne", "test_externe"]],
            "log-loss": [round(met[k]["logloss"], 4) for k in
                         ["validation", "test_interne", "test_externe"]],
            "ECE (après correction)": [round(met[k]["ece"], 4) for k in
                                       ["validation", "test_interne", "test_externe"]],
        }, hide_index=True, width="stretch")
        st.caption("La température et les seuils de refus viennent de la validation. "
                   "Le test externe n'a servi à aucun de ces réglages : l'écart entre "
                   "validation et test externe est donc le prix du changement de jeu de photos. "
                   "Le testing_set Kaggle n'est pas versionné dans le dépôt, mais ses "
                   "métriques sont enregistrées dans metadata.json.")

        st.subheader("Forme par forme (test externe)")
        par_classe = met["test_externe"]["par_classe"]
        st.dataframe({
            "forme": classes_fr,
            "précision": [round(par_classe[c]["precision"], 4) for c in classes_fr],
            "rappel": [round(par_classe[c]["recall"], 4) for c in classes_fr],
            "F1": [round(par_classe[c]["f1"], 4) for c in classes_fr],
            "photos": [par_classe[c]["support"] for c in classes_fr],
        }, hide_index=True, width="stretch")

        corr = met.get("robustesse_corruptions_validation", {})
        if corr:
            st.subheader("Photos de validation modifiées")
            st.write("Ces photos viennent de la validation, mais elles ont été changées "
                     "(lumière, bruit, flou, etc.) après coup. Le modèle ne les avait pas vues "
                     "comme ça pendant l'entraînement.")
            st.dataframe({
                "modification": list(corr.keys()),
                "exactitude": [round(float(v["accuracy"]), 4) for v in corr.values()],
                "F1 macro": [round(float(v["f1_macro"]), 4) for v in corr.values()],
                "AUC OvR macro": [round(float(v["auc_ovr_macro"]), 4) for v in corr.values()],
            }, hide_index=True, width="stretch")

        cal = meta["calibration"]
        st.subheader("Correction des probabilités")
        st.write(f"La température vaut **T = {ood['temperature']:.4f}**, calculée sur la validation. "
                 f"L'ECE de validation passe de {cal['ece_validation_avant']:.4f} à "
                 f"{cal['ece_validation_apres']:.4f} après correction. Sur le test externe, "
                 f"il passe de {cal['ece_test_externe_brute']:.4f} à "
                 f"{cal['ece_test_externe_calibree']:.4f} : on voit ici si la correction "
                 f"apprise en validation vaut aussi sur un autre jeu de photos.")

        for nom_fichier, titre in [("courbes_entrainement.png", "Courbes d'entraînement"),
                                   ("matrices_confusion.png", "Matrices de confusion"),
                                   ("robustesse_corruptions.png", "Photos modifiées pour tester la robustesse"),
                                   ("gradcam.png", "Cartes Grad-CAM sur le test interne")]:
            chemin_img = os.path.join(pack["dossier"], nom_fichier)
            if os.path.exists(chemin_img):
                st.image(chemin_img, caption=titre, width="stretch")

    with onglet_ood:
        st.subheader("Quand le modèle refuse de répondre")
        st.write(
            "Une photo peut arriver qui n'a rien d'un visage, ou qui est trop loin de "
            "celles vues en entraînement. Dans ce cas, mieux vaut ne rien dire que de "
            "donner une forme au hasard. Je contrôle deux choses, avec des seuils fixés "
            "en validation : la distance de Mahalanobis de la photo aux formes connues "
            f"(elle doit rester sous {ood['seuil_maha']:.2f}) et la confiance après "
            f"correction (au-dessus de {ood['seuil_conf']:.3f}).\n\n"
            "En validation, environ 90 % des photos passent les deux contrôles. C'est "
            "normal : chaque seuil accepte 95 % des photos de validation. Sur le test "
            "externe, le taux est plus bas : ces photos viennent d'ailleurs, elles sont "
            "donc souvent plus loin. Certaines vraies photos sont refusées plutôt que "
            "classées de travers."
        )
        acc = meta.get("ood", {}).get("acceptation", {})
        if acc:
            st.dataframe({
                "jeu de données": ["Validation", "Test interne", "Test externe"],
                "distance acceptée": [round(acc[k]["mahalanobis"], 3) for k in
                                      ["validation", "test_interne", "test_externe"]],
                "confiance acceptée": [round(acc[k]["confiance"], 3) for k in
                                       ["validation", "test_interne", "test_externe"]],
                "les deux contrôles": [round(acc[k]["combine"], 3) for k in
                                       ["validation", "test_interne", "test_externe"]],
            }, hide_index=True, width="stretch")

        imgs = meta.get("ood", {}).get("images_hors_domaine", [])
        if imgs:
            st.subheader("Les images fabriquées pour contrôler ce refus")
            st.write("Je les ai fabriquées moi-même : image unie, dégradé, damier, bruit, "
                     "un visage découpé puis mélangé, et un petit dessin. L'application les "
                     "refuse. Essayez-les dans l'onglet Prédiction. Six images suffisent à "
                     "vérifier que le refus se déclenche ; elles ne prétendent pas mesurer "
                     "sa fréquence.")
            par_ligne = [imgs[i:i + 3] for i in range(0, len(imgs), 3)]
            for groupe in par_ligne:
                colonnes = st.columns(len(groupe))
                for col, info in zip(colonnes, groupe):
                    chemin_img = os.path.join(ICI, "hors-domaine", info["fichier"])
                    with col:
                        if os.path.exists(chemin_img):
                            st.image(chemin_img, caption=f"{info['fichier']} : {info['verdict']}",
                                     width="stretch")
                        st.write(f"Distance : {info['distance_mahalanobis']:.1f} "
                                 f"({'trop loin' if info['rejet_mahalanobis'] else 'dans les clous'}). "
                                 f"Confiance : {info['confiance']:.3f} "
                                 f"({'trop basse' if info['rejet_confiance'] else 'assez haute'}).")

    st.caption(f"Modèle chargé : {nom_modele}. Entraînement et réglages : "
               f"cnn_face_shape_pytorch.ipynb, dossier du modèle : "
               f"outputs/baseline/ (metadata.json fait foi).")


if __name__ == "__main__":
    st.set_page_config(page_title="Formes de visage", layout="wide")
    afficher()
