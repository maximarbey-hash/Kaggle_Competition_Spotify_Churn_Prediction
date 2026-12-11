# Travail de nuit : résultats et soumissions

Toutes les mesures utilisent la même validation temporelle : coupures tous les 2 jours, entraînement sur le passé, validation sur les coupures du 29/10, 4/11 et 10/11.
Le notebook `Kaggle_VF.ipynb` n'a pas été modifié.

## Les fichiers à soumettre, dans cet ordre

| Fichier | Modèle | Règle de décision | % de 1 |
|---|---|---|---|
| `1_ensemble_seuil005.csv` | Ensemble (LGBM 11 var. + LGBM ~70 var. réglé par Optuna + XGBoost), 3 seeds | 1 si proba ≥ 0,05 | 50,6 % |
| `4_lgbm11_seuil005.csv` | LGBM sur vos 11 variables, 3 seeds | 1 si proba ≥ 0,05 | 43,8 % |
| `2_ensemble_45pct.csv` | Ensemble | 45 % les plus risqués | 45 % |
| `3_ensemble_55pct.csv` | Ensemble | 55 % les plus risqués | 55 % |

- `probas_test.csv` contient les probabilités brutes, pour essayer d'autres seuils sans recalculer.
- Recommandation pour la soumission finale : **le fichier 1**. La règle est justifiée par la théorie et validée sur les 3 coupures.

## Les 8 points

1. **Variables.** J'ai testé environ 35 variables supplémentaires : géographie, appareils, genre, ancienneté, diversité et goûts musicaux, artistes « à churners », nuit et week-end, sessions, pubs + erreurs, settings, help, dernières actions, taux de déclencheurs par jour.
   - Tout ensemble : AUC 0,759 → 0,766, balanced accuracy +0,001.
   - Géographie, appareils, genre et artistes n'ont aucun signal (AUC seule ≈ 0,50).
   - Ce qui compte vraiment, c'est le **volume d'activité**. Plus on écoute, plus on subit de pubs et de frustrations, et un départ est déclenché juste après l'une d'elles : `Downgrade` 42 %, `Roll Advert` 30 %, `Settings` 17 %, `Thumbs Down` 11 %.
2. **Structure.**
   - Un `train_test_split` ou une CV classique donne la même AUC que le découpage temporel (0,750 contre 0,755). Ce n'est donc pas la source de l'écart.
   - Plus de coupures aide un peu : AUC 0,749 avec 1 coupure, 0,761 avec toutes.
   - L'approche statique (une ligne par utilisateur, cible = « a churné ») fait moins bien : AUC 0,61 à 0,72.
   - Tous les modèles plafonnent : LGBM 0,761, XGB 0,759, HGB 0,755, régression logistique 0,720.
3. **Recherche de paramètres.** Optuna, 60 essais : +0,001 d'AUC par rapport à des réglages raisonnables. Les paramètres ne sont pas le problème.
4. **Fuite de données.** `last_connection` n'est **pas** une fuite dans la construction temporelle : AUC seule 0,64, et les futurs churners se sont connectés *plus* récemment (31 h contre 73 h). Elle **devient** une fuite dans la construction statique : AUC 0,875, avec des churners « absents » depuis 670 h parce qu'ils sont déjà partis.
5. **Seuil.** C'était la vraie erreur.
   - Fixer le **pourcentage** de 1 ne s'adapte pas à la population du test.
   - Pour la balanced accuracy, la règle optimale est : 1 si probabilité ≥ taux de churn moyen (≈ 0,05). En validation, elle égale l'optimum (0,696 contre 0,698).
   - Sur le test, elle donne 44 à 50 % de 1, ce qui est cohérent avec votre leaderboard (45 % > 30 %).
6. **Le test est plus risqué que le train.** Le modèle, bien calibré en validation (4,7 % prédit pour 4,3–5,2 % réel), prédit **6–7 %** de churn sur le test. Le test compte plus d'utilisateurs très actifs récemment, et ce sont eux qui churnent le plus. Une fenêtre d'historique fixe (21 ou 30 jours) ne change rien.
7. **Train avec du churn contre test sans churn.** Ce n'est pas un problème : chaque coupure reproduit exactement la situation du test (des utilisateurs encore présents dont on prédit les 10 jours suivants). C'est la meilleure construction testée.
8. **Initiative : simulation du bruit du leaderboard.**
   - Un même modèle peut afficher entre 0,646 et 0,742 sur les ~1 450 utilisateurs du public.
   - Garder la meilleure de 20 soumissions rapporte +0,024 par pure chance.
   - Les 0,72 du haut du classement correspondent donc probablement à un vrai niveau d'environ 0,70, le même que notre modèle (0,698 en validation).

## À modifier dans le notebook (2 changements)

```python
# 1) modèle non pondéré (sans class_weight="balanced"), sinon les probabilités ne sont pas calibrées
# 2) dans predire : seuil sur la probabilité au lieu du pourcentage
target = (proba >= 0.05).astype(int)
```
