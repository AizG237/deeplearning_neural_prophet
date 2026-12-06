"""Contrôle de promotion champion / challenger, fixé avant de lancer la boucle.

Deux champions : un modèle de moyenne (variantes de NeuralProphet) et un modèle d'intervalle
(conforme ou volatilité), évalué autour de la moyenne du champion.

Moyenne (perte : erreur absolue du rendement cumulé, moyenne des horizons)
  - un challenger remplace le champion seulement s'il le bat significativement
    (Diebold-Mariano unilatéral, p < dm_alpha). À défaut, le champion reste : statu quo par défaut ;
  - référence : si le naïf bat significativement le champion, c'est signalé ; retour au naïf
    seulement si `fallback_to_naive = true`.

Intervalle (perte : QLIKE)
  - même règle, avec en plus une VaR bien calibrée (Kupiec p >= kupiec_alpha) ;
  - garde-fou : si le champion échoue au test de Kupiec, il est remplacé par le candidat
    calibré de QLIKE la plus faible.
"""
from __future__ import annotations

import pandas as pd

from .evaluation import add_losses, compare, kupiec


def spec_for(kind: str, name: str, other: str | None = None) -> str:
    """Spécification utilisée pour évaluer un composant : la moyenne avec une volatilité EWMA,
    la volatilité avec une moyenne nulle (la QLIKE dépend alors de la seule volatilité)."""
    return f"{name}+{other or 'ewma'}" if kind == "mean" else f"{other or 'naive'}+{name}"


def decide(rec: pd.DataFrame, kind: str, current: str, candidates: list[str], cfg: dict, step: int = 1,
           other: str | None = None) -> dict:
    """`other` : composant associé (pour la volatilité, la moyenne du champion)."""
    p = cfg["promotion"]
    alpha, h = float(cfg["forecast"]["alpha"]), int(cfg["forecast"]["horizon"])
    loss = "ae" if kind == "mean" else "qlike"
    rec = add_losses(rec, alpha) if "ae" not in rec else rec
    champ = spec_for(kind, current, other)

    rows = []
    for c in candidates:
        s = spec_for(kind, c, other)
        g = rec[rec["model"] == s]
        if g.empty:
            continue
        h1 = g[g["h"] == 1].sort_values("origin")
        k = kupiec((h1["y"] < h1["lo"]).to_numpy(), alpha / 2)
        row = {"candidate": c, "n_origins": g["origin"].nunique(),
               "MASE": g["ae"].mean() / g["y"].abs().mean(), "QLIKE": g["qlike"].mean(),
               "Coverage": ((g["y"] >= g["lo"]) & (g["y"] <= g["hi"])).mean(),
               "var_hit_rate": k["rate"], "kupiec_p": k["p_value"], "is_champion": c == current}
        if c != current:
            t = compare(rec, s, champ, loss, h, step)
            row.update(dm_stat=t["stat"], p_better_than_champion=t["p_a_better"])
        rows.append(row)
    table = pd.DataFrame(rows)
    metric = "MASE" if kind == "mean" else "QLIKE"
    calibrated = lambda r: kind == "mean" or (pd.notna(r["kupiec_p"]) and r["kupiec_p"] >= p["kupiec_alpha"])

    eligible = table[(~table["is_champion"]) & (table["p_better_than_champion"] < p["dm_alpha"])] \
        if "p_better_than_champion" in table else table.iloc[0:0]
    eligible = eligible[eligible.apply(calibrated, axis=1)] if not eligible.empty else eligible
    new, reason = current, "aucun challenger significativement meilleur : statu quo"
    if not eligible.empty:
        best = eligible.sort_values(metric).iloc[0]
        new = best["candidate"]
        reason = f"{new} bat {current} ({metric} {best[metric]:.4f}, DM p={best['p_better_than_champion']:.3f})"

    ref = p.get("reference", "naive")
    if kind == "mean" and new != ref and (rec["model"] == spec_for(kind, ref)).any():
        t = compare(rec, spec_for(kind, ref), spec_for(kind, new), loss, h, step)
        if pd.notna(t["p_a_better"]) and t["p_a_better"] < p["dm_alpha"]:
            if p.get("fallback_to_naive", True):
                new, reason = ref, f"garde-fou : le naïf bat significativement {new} (p={t['p_a_better']:.3f})"
            else:
                reason += f" ; ALERTE : le naïf bat significativement {new} (p={t['p_a_better']:.3f})"
    if kind == "vol":
        cur = table[table["candidate"] == new]
        if not cur.empty and not calibrated(cur.iloc[0]):
            ok = table[table.apply(calibrated, axis=1)].sort_values(metric)
            if not ok.empty:
                fallback = ok.iloc[0]["candidate"]
                reason = f"garde-fou : VaR de {new} mal calibrée (Kupiec p={cur.iloc[0]['kupiec_p']:.3f}) -> {fallback}"
                new = fallback

    return {"kind": kind, "previous": current, "new": new, "changed": new != current,
            "reason": reason, "table": table}
