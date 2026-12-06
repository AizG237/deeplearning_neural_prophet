## Méthode

### Ce que l'on prévoit
Les **log-rendements** de KO (cours ajusté des dividendes) de 1 à 5 séances, et leur **variance**.
Le prix affiché vient de la reconstruction `P(t+h) = P(t) · exp(somme des rendements prévus)`.
Un cours boursier est quasi une marche aléatoire : la moyenne est peu prévisible, la volatilité l'est
davantage (grappes de volatilité). Le modèle sépare donc les deux :

- **moyenne** : naïf (rendement nul), dérive, retour à la moyenne mobile 20 jours, NeuralProphet
  (AR-Net sur rendements), NeuralProphet avec sous-jacents en régresseurs retardés (PEP, XLP, S&P 500, VIX) ;
- **volatilité** : EWMA (RiskMetrics, λ = 0,94), GARCH(1,1), GJR-GARCH(1,1) Student-t, HAR-RV
  (volatilité de Garman-Klass).

L'intervalle à 90 % combine la moyenne prévue et l'écart-type prévu ; sa borne basse à 1 jour est la VaR 95 %.

### Comment on évalue
- **Backtest glissant** : à chaque origine, le modèle ne voit que le passé ; réestimation périodique.
- **MASE** : erreur du modèle / erreur du naïf. Sous 1, le modèle bat « demain = aujourd'hui ».
- **Diebold-Mariano** (correction HLN) : la différence avec la référence est-elle significative ?
- **QLIKE** : qualité de la variance prévue (robuste au bruit du proxy).
- **Couverture** de l'intervalle à 90 %, **Kupiec** et **Christoffersen** pour la VaR.

### Comment le système se maintient
1. Chaque soir de bourse : téléchargement, évaluation des prévisions échues, surveillance, prévision.
2. Chaque prévision est écrite dans un **registre en ajout seul** : l'évaluation live ne peut pas être retouchée.
3. Chaque vendredi (ou sur alerte) : **réentraînement** sur les données à jour, puis **contrôle de
   promotion** : un challenger ne remplace le champion que s'il le bat significativement
   (DM unilatéral, p < 0,05) ; pour la volatilité, sa VaR doit aussi être bien calibrée.
   Garde-fou : si le naïf bat significativement le champion, retour au naïf.
4. Alertes : dérive des rendements (Kolmogorov-Smirnov), changement de régime de volatilité,
   couverture < 80 %, VaR mal calibrée, champion battu par le naïf → réentraînement anticipé.
5. Tout est tracé dans **MLflow** (DagsHub) : paramètres, métriques par horizon, empreinte des données,
   commit git, décisions, et version du modèle avec l'alias `champion` dans le Model Registry.

### « Le modèle s'améliore-t-il avec le temps ? »
On ne l'attend pas des mois : on **rejoue** la boucle sur 2019-2026, séance par séance, avec plusieurs
politiques (jamais réentraîné, mensuel, hebdomadaire, fenêtre glissante, sélection champion / challenger),
et on compare leurs pertes mois par mois. Réentraîner plus ne garantit pas de faire mieux : la réponse
est empirique, et peut être « non ».

### Limites
- Les prévisions de moyenne ne battent en général pas le naïf : c'est attendu sur un marché liquide.
- L'intervalle est gaussien sur le rendement cumulé : les queues épaisses à 1 jour sont sous-estimées
  sauf pour GJR-t.
- Outil pédagogique : aucune recommandation d'investissement.
