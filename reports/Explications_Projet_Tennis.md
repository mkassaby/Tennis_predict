# Explications du Projet d'Analyse des Matchs de Tennis

> **Correction (7 décembre 2026).** Les scores de ce document (par exemple un ROC-AUC de 93,3 %) étaient gonflés par une fuite de données dans le notebook : les colonnes du gagnant et du perdant n'avaient pas été permutées avec les joueurs tirés au hasard, si bien qu'un modèle pouvait deviner le vainqueur. Après correction, sur les matchs de test 2023-2025, la précision est d'environ 64 % et le ROC-AUC d'environ 0,71, soit à peu près le niveau du simple pronostic « le mieux classé gagne » (62,9 %). Voir le README pour le détail. Les conclusions ci-dessous sont à relire à la lumière de ces chiffres.

## Introduction
Ce document fournit des explications simples en français sur chaque étape du projet d'analyse et de prédiction des matchs de tennis professionnels. Il est conçu pour clarifier la méthodologie, les résultats obtenus et leur signification.

## 1. Collecte et Importation des Données

Dans cette première étape, nous avons rassemblé des informations sur plus de 56 000 matchs de tennis professionnels. Ces données comprennent:
- La date et le lieu des matchs
- Les noms des joueurs
- Leurs classements mondiaux au moment du match
- Le résultat final
- La surface de jeu (gazon, terre battue, dur)
- Des caractéristiques physiques des joueurs (taille, âge)

Ces données constituent la base de notre analyse et nous permettront de développer un modèle prédictif des résultats de matchs.

## 2. Exploration et Visualisation des Données

L'analyse initiale des données nous a révélé plusieurs informations intéressantes:

**Distribution des surfaces de jeu:**
- 56,19% des matchs sont joués sur surface dure
- 31,58% sur terre battue
- 10,39% sur gazon
- 1,84% sur d'autres surfaces

**Caractéristiques des joueurs:**
- La taille moyenne des joueurs est de 186,7 cm
- Le joueur le plus petit mesure 163 cm
- Le joueur le plus grand mesure 211 cm

Ces informations sont cruciales car les performances des joueurs peuvent varier considérablement selon la surface de jeu, et les caractéristiques physiques peuvent influencer certains aspects du jeu comme le service.

## 3. Nettoyage et Gestion des Données Manquantes

Certaines données étaient manquantes dans notre ensemble, notamment:
- Certains classements mondiaux
- Des points au classement ATP
- Des informations sur les têtes de série dans certains tournois

Pour traiter ce problème, nous avons:
1. Créé des indicateurs (flags) pour chaque valeur manquante
2. Remplacé les valeurs manquantes par la médiane des valeurs historiques du même joueur
3. Conservé les indicateurs de valeurs manquantes comme variables potentiellement utiles pour le modèle

Cette approche nous permet d'utiliser au maximum les données disponibles sans introduire de biais significatifs.

## 4. Ingénierie des Caractéristiques

Pour améliorer notre capacité prédictive, nous avons créé plusieurs nouvelles variables:

**Classements Elo:**
Nous avons implémenté un système de classement Elo (similaire à celui utilisé aux échecs) qui évalue la force relative des joueurs en fonction de leurs résultats. Ce système est plus dynamique et souvent plus précis que les classements officiels ATP.

**Variables différentielles:**
- Différence de classement entre les deux joueurs
- Différence d'âge
- Différence de taille

**Indicateurs de forme récente:**
- Ratio de victoires sur les 10 derniers matchs
- Performance récente sur la surface spécifique du match

**Confrontations directes:**
Historique des matchs précédents entre les deux joueurs concernés.

Ces nouvelles variables permettent de capturer des aspects importants de la dynamique du tennis qui ne sont pas directement présents dans les données brutes.

## 5. Modélisation et Sélection d'Algorithmes

Pour prédire les résultats des matchs de tennis, nous avons utilisé une approche méthodique d'entraînement et d'évaluation de modèles. Voici le processus complet:

1. **Préparation des données**
   - Division des données en ensembles d'entraînement (80%) et de test (20%)
   - Séparation chronologique: les matchs plus anciens sont utilisés pour l'entraînement, les plus récents pour les tests
   - Identification des variables prédictives (X) et de la variable cible (y - le gagnant du match)

2. **Entraînement initial des modèles**
   - Nous avons d'abord entraîné plusieurs modèles avec leurs paramètres par défaut:
     * Régression Logistique
     * Random Forest (forêt aléatoire)
     * Gradient Boosting
   - Cette étape permet d'obtenir une première évaluation rapide des performances

3. **Validation croisée pour évaluation robuste**
   - Application d'une validation croisée en 5 parties (5-fold cross-validation)
   - Chaque modèle est entraîné et évalué 5 fois sur différentes portions des données
   - Cette méthode fournit une estimation plus fiable des performances que l'entraînement simple
   - Les scores ROC-AUC moyens obtenus sont:
     * Régression Logistique: 0.729
     * Random Forest (base): 0.933
     * Gradient Boosting: 0.927
   - La validation croisée a confirmé que le Random Forest était le modèle le plus performant

4. **Optimisation des hyperparamètres avec GridSearch**
   - Après avoir identifié le Random Forest comme meilleur modèle, nous l'avons optimisé
   - Utilisation de GridSearchCV pour tester systématiquement différentes combinaisons d'hyperparamètres
   - Les hyperparamètres testés incluent:
     * `n_estimators`: [200, 400, 600, 800] (nombre d'arbres)
     * `max_depth`: [10, 15, 20, None] (profondeur maximale des arbres)
     * `min_samples_leaf`: [1, 2, 3, 4] (nombre minimum d'échantillons par feuille)
     * `max_features`: ['sqrt', 'log2'] (nombre de caractéristiques considérées à chaque division)
   - GridSearchCV utilise également la validation croisée pour tester chaque combinaison
   - Cette recherche exhaustive permet de trouver la configuration optimale

5. **Résultats de l'optimisation**
   - Les meilleurs hyperparamètres identifiés pour le Random Forest sont:
     * `n_estimators`: 600
     * `max_depth`: 15
     * `min_samples_leaf`: 3
     * `max_features`: 'sqrt'
   - De façon intéressante, l'optimisation n'a que légèrement amélioré les performances
   - Cela suggère que le modèle de base avec paramètres par défaut était déjà bien adapté au problème

6. **Entraînement final et évaluation**
   - Entraînement du modèle Random Forest optimisé sur l'ensemble complet des données d'entraînement
   - Évaluation sur l'ensemble de test indépendant
   - Validation supplémentaire sur les matchs très récents (2023-2025)
   - Cette validation temporelle confirme la robustesse du modèle face à l'évolution du tennis

Les métriques clés utilisées pour évaluer les modèles sont:
- **Accuracy (Précision)**: Pourcentage de prédictions correctes
- **F1-Score**: Moyenne harmonique entre précision et rappel, particulièrement utile si les classes sont déséquilibrées
- **ROC-AUC**: Aire sous la courbe ROC, mesure la capacité du modèle à distinguer les matchs gagnés et perdus

Le Random Forest s'est révélé être le modèle le plus performant avec un score ROC-AUC de 93.3%, ce qui indique une excellente capacité à prédire les résultats des matchs de tennis.

## 6. Optimisation des Modèles

Pour améliorer encore notre modèle Random Forest, nous avons:
1. Utilisé une recherche par validation croisée pour identifier les meilleurs paramètres
2. Testé différentes combinaisons de:
   - Nombre d'arbres de décision
   - Profondeur maximale des arbres
   - Nombre minimum d'échantillons par feuille
   - Méthode de sélection des caractéristiques

Les meilleurs paramètres trouvés sont:
- 600 arbres de décision
- Profondeur maximale de 15
- Minimum de 3 échantillons par feuille
- Sélection des caractéristiques par racine carrée du nombre total

## 7. Évaluation et Interprétation des Résultats

L'analyse de notre modèle final montre que:

**Les variables les plus importantes pour prédire les résultats sont:**
1. Les classements Elo des joueurs
2. Les performances récentes (ratio de victoires sur les 10 derniers matchs)
3. Les classements officiels ATP
4. Les performances spécifiques sur la surface du match
5. Les différences d'âge et de taille

**Stabilité du modèle:**
La validation croisée a confirmé que notre modèle maintient sa performance élevée sur différentes portions des données, ce qui indique sa robustesse.

## 8. Application Pratique: Simulation de Matchs

Notre modèle permet de simuler des matchs hypothétiques entre n'importe quels joueurs. Par exemple, une simulation entre Novak Djokovic et Carlos Alcaraz nous donnerait:
- La probabilité de victoire de chaque joueur
- L'impact de la surface (Djokovic pourrait être favorisé sur dur, Alcaraz sur terre battue)
- L'effet de la forme récente des deux joueurs

Ces simulations peuvent être utiles pour:
- Les amateurs de tennis souhaitant anticiper les résultats
- Les analystes sportifs préparant des commentaires
- Les entraîneurs développant des stratégies
- Les paris sportifs (bien que ce ne soit pas l'objectif principal du projet)

## Conclusion

Ce projet démontre qu'il est possible de prédire avec une précision élevée les résultats des matchs de tennis professionnels en utilisant une combinaison de statistiques officielles et de variables dérivées. Notre modèle Random Forest atteint une précision de 93,3%, ce qui est remarquable pour un sport aussi complexe et parfois imprévisible que le tennis.

Les facteurs les plus déterminants pour prédire l'issue d'un match sont les classements Elo, les performances récentes et les performances spécifiques à la surface du match. Les caractéristiques physiques comme la taille ont un impact, mais moins significatif.

Ces résultats confirment certaines intuitions des experts du tennis, mais quantifient également leur importance relative, offrant ainsi une perspective objective sur les facteurs de succès dans ce sport. 