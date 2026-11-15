# Prédiction du risque de santé mentale chez les étudiants

Prototype de classification supervisée qui estime le niveau de risque de santé mentale d'un étudiant
(`Low = 0`, `Medium = 1`, `High = 2`) à partir de ses habitudes de vie, de son environnement et de son parcours.

> ⚠️ **Projet strictement pédagogique.** Le modèle n'est **pas** un outil de diagnostic, de dépistage clinique,
> de décision disciplinaire ou de sélection d'étudiants. Il peut seulement aider à **orienter** vers des ressources
> d'accompagnement, avec un humain qui décide.

- **Dataset :** [Mental Health Risk Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/maqdadali/mental-health-risk-prediction-dataset-students) — 2000 étudiants, 15 variables + la cible.
- **Jira :** _lien à ajouter_

---

## Structure du projet

```text
mental-health-risk/
├── data/
│   ├── raw/student_mental_health.csv     # données brutes
│   └── processed/train.csv, test.csv     # split 80/20 (données brutes, non transformées)
├── notebooks/
│   ├── 01_eda.ipynb                      # exploration : qualité, cible, outliers, corrélations
│   ├── 02_preprocessing.ipynb            # split, imputation, IQR, encodage, scaling, pipeline
│   ├── 03_training.ipynb                 # 3 modèles comparés (CV + test + matrices de confusion)
│   └── 04_optimisation.ipynb             # GridSearch / RandomizedSearch, évaluation, erreurs, sauvegarde
├── src/pipeline.py                       # code partagé : chargement, pipeline, métriques
├── dag/mental_health_dag.py              # DAG Airflow : prepare -> train -> evaluate
├── app/app.py                            # application Streamlit
├── models/best_model.joblib              # pipeline complet (preprocessing + scaler + modèle)
├── tests/test_project.py                 # tests rapides (données, modèle, application)
├── docs/                                 # explications du code et des concepts ML
├── docker-compose.yml                    # Airflow en local
└── requirements.txt
```

## Démarche

| Étape | Ce qui est fait | Où |
|---|---|---|
| 1. EDA | dimensions, types, valeurs manquantes (7 colonnes, 2–5 %), doublons (0), incohérences (37 lignes avec réseaux sociaux > temps d'écran), outliers IQR, cible équilibrée, corrélations | `01_eda` |
| 2. Préparation | split 80/20 stratifié **avant** tout calcul ; médiane / mode ; clipping IQR ; encodage ordinal + One-Hot ; StandardScaler ; **pas de SMOTE** (classes équilibrées) ; tout dans un `Pipeline` → pas de data leakage | `02_preprocessing`, `src/pipeline.py` |
| 3. Modèles | Régression logistique, Random Forest, Gradient Boosting — mêmes données, validation croisée 5 folds | `03_training` |
| 4. Optimisation | GridSearchCV (LogReg), RandomizedSearchCV (Gradient Boosting), choix par F1 en CV, évaluation sur le test, analyse des erreurs, sauvegarde `.joblib` | `04_optimisation` |
| 5. Automatisation | DAG Airflow hebdomadaire + application Streamlit | `dag/`, `app/` |

## Résultats (jeu de test : 400 étudiants jamais vus)

| Modèle (après optimisation) | F1 CV | Accuracy | Précision | Rappel | F1 | Rappel High | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Régression logistique** ✅ | **0.758** | **0.772** | **0.775** | **0.772** | **0.773** | 0.846 | **0.918** |
| Gradient Boosting | 0.705 | 0.702 | 0.696 | 0.701 | 0.698 | 0.824 | 0.879 |

**Pourquoi la régression logistique ?** Meilleur F1 en validation croisée et sur le test, très bon rappel sur la classe
High (85 % des étudiants à risque élevé détectés, **1 seul sur 136** classé Low), et surtout **interprétable**.
Les modèles à arbres sur-apprennent (F1 train = 1.00 pour Random Forest contre 0.69 en CV).

**Facteurs principaux :** le sommeil (le plus fort), le GPA, le soutien familial et l'activité physique diminuent le risque ;
le stress financier, les antécédents de santé mentale, le job étudiant et les réseaux sociaux l'augmentent.

**Limites :** ≈ 1 étudiant sur 4 mal classé, surtout entre classes voisines (Medium est la plus difficile, F1 ≈ 0.67) ;
données déclaratives et petit échantillon ; corrélations ≠ causes.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
```

## Exécution

```bash
# 1. Notebooks, dans l'ordre (02 crée train/test.csv, 04 crée models/best_model.joblib)
jupyter notebook notebooks/

# 2. Application Streamlit
streamlit run app/app.py         # http://localhost:8501

# 3. Tests
python tests/test_project.py
```

### Airflow (via Docker, Airflow ne tourne pas nativement sous Windows)

```bash
docker compose up -d             # puis http://localhost:8080 (pas de login en local)
```

Le DAG `mental_health_pipeline` s'exécute **chaque semaine** (`@weekly`) :
`prepare_data` → `train_model` → `evaluate_model`.
Chaque tâche a 1 retry ; en cas d'échec, l'erreur est loggée (`on_failure_callback`) et visible dans l'interface
(Grid view → logs de la tâche). `evaluate_model` échoue volontairement si le F1 tombe sous 0.70.
Les métriques de la dernière exécution sont écrites dans `models/metrics.json`.

Lancer une exécution manuelle : bouton « Déclencher » dans l'interface, ou
`docker compose exec airflow airflow dags test mental_health_pipeline`.
Si le DAG apparaît en pause (interrupteur à côté du nom), l'activer pour que le planning hebdomadaire tourne.

![Airflow](docs/screenshots/airflow.jpg)

## Application Streamlit

On remplit le formulaire de l'étudiant, on clique sur **Prédire**, et l'application affiche le niveau de risque.
Les champs ont des bornes (min / max) et l'application refuse un temps sur les réseaux sociaux supérieur au temps d'écran.

![Application](docs/screenshots/prediction.jpg)

## Documentation

- [docs/EXPLICATION_CODE_NOTEBOOKS.md](docs/EXPLICATION_CODE_NOTEBOOKS.md) — explication du code et des choix techniques.
- [docs/GUIDE_CONCEPTS_ML.md](docs/GUIDE_CONCEPTS_ML.md) — concepts ML (IQR, imputation, scaling, encodage, data leakage, métriques…).
