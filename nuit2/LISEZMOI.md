# Nuit 2 : les 5 pistes demandées

Point de comparaison : `Kaggle_VF` (LightGBM, 11 variables, seuil 0,05). Balanced accuracy (BA) en validation : **0,691**.

| # | Notebook | Ce qui change par rapport à Kaggle_VF | AUC | BA validation | Part de 1 sur le test | Fichier à soumettre |
|---|----------|---------------------------------------|-----|---------------|-----------------------|---------------------|
| 1 | `1_sans_last_connection.ipynb` | `last_connection` est retirée | 0,748 | **0,692** | 42,5 % | `1_sans_last_connection_predictions.csv` |
| 2 | `2_optuna.ipynb` | Optuna (30 essais par modèle) au lieu de GridSearchCV | 0,752 | **0,691** | 42,1 % | `2_optuna_predictions.csv` |
| 3 | `3_classique_balanced_accuracy.ipynb` | 68 nouvelles variables, sans aucune variable de connexion ; Optuna maximise directement la BA ; 5 modèles | 0,754 (0,763 sur le test temporel) | **0,695** (0,70 sur le test temporel) | 43,9 % | `3_classique_predictions.csv` |
| 4 | `4_from_scratch.ipynb` | Repart de zéro : coupure chaque jour, 116 variables, LightGBM avec 5 graines | 0,76 | **0,692 – 0,695** | 46,3 % | `4_from_scratch_submission.csv` |
| 5 | `5_innovation.ipynb` | Modèle de survie (« hazard »), séquences brutes jour par jour, réseau de neurones, blend | 0,70 – 0,762 | **0,646 – 0,698** | 34,5 % / 42,2 % | `5_blend_predictions.csv` |

## Conclusion principale

Cinq approches très différentes ont été testées :
- avec ou sans `last_connection` ;
- avec une grille ou avec Optuna ;
- avec 11 ou 68 variables ;
- un modèle refait de zéro par quelqu'un qui n'avait pas vu notre travail ;
- un modèle de survie et un réseau de neurones.

**Toutes finissent entre 0,69 et 0,70 de BA.** Le plafond vient donc des données (le churn est en grande partie aléatoire), pas de notre code. Sur le classement public, il n'y a qu'environ 1 450 utilisateurs, et le hasard seul fait varier le score d'environ ± 0,03. Un écart de 0,005 entre deux de nos notebooks est donc invisible au classement.

## Détail par piste

**1. Sans `last_connection`** : on obtient 0,692 contre 0,691 avec. Retirer la variable ne coûte rien et ne fait rien gagner. Cette version supprime le doute sur la fuite de données.

**2. Optuna** : il trouve des paramètres un peu différents, mais le score est le même (0,691). Le réglage des paramètres n'était pas le problème.

**3. Méthode classique, 68 variables**
- Variables ajoutées :
  - nuit, soir, week-end ;
  - sessions ;
  - nombre et type d'appareils (OS, navigateur) ;
  - état, revenu médian de l'état, taille de ville ;
  - genre ;
  - ancienneté ;
  - diversité musicale ;
  - pubs, erreurs, settings ;
  - changements d'abonnement.
- **Inutiles** (taux de churn identique quelle que soit la valeur) : genre (F 4,9 % / M 5,2 %), OS, navigateur, nombre d'appareils, revenu de l'état, taille de ville, ancienneté, nuit/jour.
- **Utiles** : les pouces bas et les « frustrations » par jour, l'activité par jour, les pouces haut par chanson, et le passage gratuit → payant (7,4 % de churn, contre 3,3 % pour ceux qui restent gratuits).
- Le meilleur modèle est LightGBM : BA 0,695 en validation croisée, 0,70 sur une vraie validation dans le temps (entraînement jusqu'au 30/10, test le 09/11). C'est un léger mieux, mais il reste dans le bruit.

**4. From scratch** : l'agent a reçu uniquement l'énoncé et les données, et il retrouve exactement le même plafond (AUC 0,76, BA 0,69). C'est la meilleure preuve que notre modèle n'avait pas de bug caché.

**5. Innovation**
- **Hazard** (prédire « part demain ? » puis convertir à 10 jours) : c'est moins bon (0,677). Le signal à 1 jour est trop rare (0,5 % de churn par jour).
- **Séquences brutes** (l'activité jour par jour donnée telle quelle) : c'est aussi bon que nos variables fabriquées à la main (0,696), mais pas meilleur.
- **Réseau de neurones** : c'est nettement moins bon (0,646). Il y a trop peu de churners pour lui.
- **Blend** (moyenne des 3 meilleurs) : c'est la meilleure AUC (0,762) et la meilleure BA (0,698), mais le gain n'est que de +0,002.

## Quoi soumettre (dans cet ordre)

1. `3_classique_predictions.csv` : le meilleur score honnête en validation, sans variable de connexion.
2. `5_blend_predictions.csv` : un mélange de 3 modèles, en général plus stable.
3. `4_from_scratch_submission.csv` : une construction totalement indépendante de la nôtre.

Ces trois fichiers donnent environ 42 à 46 % de 1. C'est normal : la population du test est plus « à risque » que celle de la validation.
