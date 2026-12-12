# Nuit 3 : améliorer `Kaggle_Maxime`

**Livrable** : `Kaggle_Maxime_nuit3.ipynb`, qui a le même squelette que `Kaggle_Maxime` et tourne de bout en bout (environ 35 min). Il produit `submission_nuit3.csv` : 2 904 lignes, 41 % de 1.

## Résultat

| | BA (validation, 4 dates) | BA « façon test » | AUC |
|---|---|---|---|
| `Kaggle_Maxime` (12 variables) | 0,689 | 0,662 | 0,756 |
| **Nuit 3** | **0,702** | **0,675** | **0,764** |

**Le gain est de +0,013**, et il est régulier : il se vérifie sur chacune des 4 dates de validation, et aussi sur la date du 10/11 qu'Optuna n'avait jamais vue (0,709 contre 0,697).

La BA « façon test » donne plus de poids aux utilisateurs de validation qui ressemblent à ceux du test. C'est elle qui prédisait le mieux le score Kaggle : 0,662–0,669 pour `Kaggle_Maxime`, contre 0,665 obtenus sur Kaggle. **Il faut donc s'attendre à environ 0,675–0,68 sur Kaggle**, pas à 0,70 garanti.

## La découverte de la nuit : le mécanisme du churn

Dans les données, la page `Cancel` n'arrive **que** juste après 4 pages, avec des probabilités très différentes :

| Page juste avant | Gratuit | Payant |
|---|---|---|
| Roll Advert (pub) | 0,36 % | **2,11 %** |
| Downgrade | – | 1,44 % |
| Settings | 0,80 % | 0,67 % |
| Thumbs Down | 0,48 % | 0,22 % |
| Toutes les autres pages | 0 % | 0 % |

Le churn est donc un **tirage au sort à chaque déclencheur**. Une pub subie par un payant est 6 fois plus dangereuse qu'une pub subie par un gratuit, alors que `frustrations_per_day` les compte pareil.

D'où la variable **`expo_pj`** = Σ (déclencheurs × leur probabilité) / jours. Seule, c'est la meilleure variable trouvée (AUC 0,72, contre 0,70 pour `frustrations_per_day`). Elle est déclinée en 3 et 7 derniers jours, en moyennes qui « oublient » le passé (`expo_ewm2/5/10`), et en risque théorique sur 10 jours : 1 − exp(−10 × exposition par jour).

## Tout ce qui a été testé

On part des 12 variables de base, avec des coupures tous les 2 jours, 4 dates de validation et 2 graines. Le bruit entre deux essais est d'environ ±0,002.

| Essai | BA | BA façon test | Verdict |
|---|---|---|---|
| Base 12 variables | 0,690 | 0,666 | référence |
| Coupures tous les 4 j / 2 j / tous les jours | 0,689 / 0,690 / 0,691 | ≈ 0,665 | aucun effet |
| + abonnement (ancienneté, durée du niveau actuel, changements de niveau, part payant) | 0,691 | 0,666 | aucun effet |
| + heure locale (fuseau horaire de l'État, heure d'été) : matin, soir, nuit, week-end, heures de bureau, entropie des heures | 0,691 | 0,662 | aucun effet |
| + statique (OS, navigateur, mobile, État, région, fuseau, nb d'utilisateurs de la même ville ou du même appareil, genre) | **0,674** | **0,649** | **nuisible** : du bruit que le modèle apprend |
| + pages par chanson | 0,691 | 0,666 | aucun effet |
| + fenêtres 1, 3 et 7 jours | 0,690 | 0,665 | aucun effet |
| + jours depuis la dernière page Downgrade, pub, Settings… | 0,691 | 0,666 | aucun effet |
| + sessions | 0,695 | 0,668 | gardé |
| + musique (variété, artiste et chanson favoris, top 100) | 0,694 | 0,669 | gardé |
| + activité (événements par jour, historique) | 0,694 | 0,666 | gardé |
| + exposition aux déclencheurs | 0,695 | 0,671 | **gardé (meilleur gain façon test)** |
| Sessions + musique + activité + exposition, LightGBM régularisé | 0,700 | 0,673 | |
| idem + **Optuna** (40 essais, date du 10/11 gardée de côté) | **0,704** | **0,677** | **retenu** |
| Modèle en deux étages (prédire l'exposition future, puis le churn) | 0,701 | 0,674 | gain dans le bruit, trop complexe |
| Contraintes de monotonie | 0,701 | 0,675 | légèrement moins bien |
| Régression logistique seule / mélange avec LightGBM | 0,691 / 0,703 | 0,661 / 0,676 | pas mieux |
| Ensemble LightGBM + XGBoost + HistGradientBoosting | 0,698 | 0,667 | pas mieux |
| XGBoost réglé par Optuna (30 essais) | 0,700 | 0,667 | moins bien que LightGBM |
| Mélange LightGBM Optuna + XGBoost Optuna | 0,701 | 0,672 | moins bien que LightGBM seul |
| Élagage des variables peu importantes (47 → 43) | 0,700 | 0,673 | moins bien |
| Seuil 0,45 / 0,50 / 0,55 | 0,695 / **0,704** / 0,690 | 0,660 / **0,677** / 0,670 | 0,5 reste optimal |

## Ce qu'on a appris sur tes pistes

- **Durée d'abonnement** : l'ancienneté n'a aucun lien avec le churn (AUC 0,50). Le niveau actuel compte, mais il était déjà dans `subscription_type`.
- **Décalage horaire** : les heures sont stockées dans un fuseau unique. Après conversion en heure locale (fuseau de l'État + heure d'été jusqu'au 04/11), écouter le matin, le soir, la nuit ou le week-end ne change rien au churn.
- **Value counts (appareil, lieu)** : chaque utilisateur n'a qu'**un** lieu et **un** appareil sur toute la période. Les nombres d'utilisateurs de la même ville ou du même appareil n'apportent que du bruit.
- **Variété musicale** : utile, mais pour une raison détournée. Les gros auditeurs répètent plus les mêmes artistes, et ils sont plus exposés aux pubs et aux pouces bas.

## Pourquoi on ne peut pas promettre 0,70 sur Kaggle

1. **Le churn est un tirage au sort.** Même un utilisateur très frustré a seulement 5 à 10 % de chances de partir dans les 10 jours. Aucun modèle ne peut deviner le résultat d'un tirage, seulement son risque. Toutes nos approches plafonnent autour d'une AUC de 0,76.
2. **Le test est différent du train.** Ses utilisateurs sont environ deux fois plus actifs, et il semble enrichi en futurs churners : l'estimation donne environ 26 % de churners. Sur cette population, notre BA baisse d'environ 0,025. C'est l'écart entre la validation et Kaggle.

## Quoi soumettre

1. **`nuit3/submission_nuit3.csv`**, le meilleur modèle. Il diffère de `submission_maxime.csv` sur 259 utilisateurs.
2. Pour la sélection finale de Kaggle, garde aussi `submission_v2_moyenne.csv` ou `submission_maxime.csv`, qui reposent sur une autre construction.
