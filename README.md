# LoanPredict AI - Prédiction d'approbation de prêt bancaire

Application Streamlit qui estime la probabilité d'approbation d'une demande de prêt et compare deux modèles de classification (régression logistique et Random Forest) sur un jeu de données public de demandes de crédit.

**[Voir la démo en ligne](https://loan-approval-app-txp6suqmdfpxuuqkmspb9s.streamlit.app/)**

## Ce que fait l'application

- **Exploration des données** : répartition des demandes approuvées et refusées, valeurs manquantes, distributions (revenu, montant, durée), matrice de corrélation.
- **Simulation d'une demande** : choix du modèle, probabilité d'approbation et facteurs pris en compte.
- **Performance des modèles** : métriques sur le jeu de test, matrice de confusion, importance des variables.

## Données et préparation

- 614 demandes de prêt (jeu de données public *Loan Prediction*), découpage stratifié 80 / 20 : 491 en entraînement, 123 en test.
- Imputation des valeurs manquantes (mode pour les variables catégorielles, médiane pour le montant).
- Feature engineering : ratio mensualité / revenu, logarithme des revenus et montants, revenu total du foyer, encodage de la zone géographique.
- Standardisation des variables pour la régression logistique.

## Résultats

| Métrique (jeu de test, 123 demandes) | Régression logistique | Random Forest |
|---|---|---|
| AUC | 0,867 | 0,837 |
| AUC en validation croisée (5 plis, entraînement) | 0,72 ± 0,05 | 0,75 ± 0,04 |
| Précision (classe « approuvé ») | 83,2 % | 87,2 % |
| Rappel (classe « approuvé ») | 98,8 % | 88,2 % |
| Demandes à refuser correctement refusées | 21 / 38 (55 %) | 27 / 38 (71 %) |

## Lecture métier

Pour une banque, l'erreur la plus coûteuse est d'**accorder un prêt qui aurait dû être refusé**. Sur ce critère, le Random Forest est nettement meilleur : il laisse passer 11 mauvaises demandes sur 38, contre 17 pour la régression logistique, qui approuve presque tout.

La régression logistique garde l'avantage de l'interprétabilité, importante en crédit. Une piste d'amélioration est d'ajuster son seuil de décision pour mieux filtrer les demandes à risque.

## Limites

- Jeu de test petit (123 demandes) : l'AUC mesurée en validation croisée (0,72 à 0,75) est une estimation plus fiable que celle du jeu de test.
- Peu de variables, et l'historique de crédit domine les prédictions.
- Projet pédagogique : il ne remplace pas une politique d'octroi réelle, soumise à des exigences réglementaires et d'équité.

## Stack technique

Python, scikit-learn, pandas, Plotly, Streamlit, joblib

## Lancer le projet en local

```bash
pip install -r requirements.txt
python train_models.py   # réentraîne les modèles (facultatif)
streamlit run app.py
```
