"""DAG Airflow : préparation -> entraînement -> évaluation du modèle de risque de santé mentale.

Chaque tâche lit/écrit des fichiers, donc elles restent indépendantes et relançables une par une.
"""
import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task

ROOT = Path(__file__).resolve().parents[1]  # racine du projet
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data/raw/student_mental_health.csv"
TRAIN = ROOT / "data/processed/train.csv"
TEST = ROOT / "data/processed/test.csv"
MODEL = ROOT / "models/best_model.joblib"
METRICS = ROOT / "models/metrics.json"
MIN_F1 = 0.70  # en dessous, la tâche d'évaluation échoue (alerte visible dans Airflow)


def alert_on_failure(context):
    """Appelé par Airflow quand une tâche échoue (après les retries)."""
    logging.error("Échec de la tâche %s : %s", context["task_instance"].task_id, context.get("exception"))


@dag(
    schedule="@weekly",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    is_paused_upon_creation=False,  # le planning hebdomadaire est actif dès le premier lancement
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2), "on_failure_callback": alert_on_failure},
    tags=["mental-health", "ml"],
)
def mental_health_pipeline():

    @task
    def prepare_data():
        from sklearn.model_selection import train_test_split
        from src.pipeline import TARGET, load_data

        X, y = load_data(RAW)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        X_train.assign(**{TARGET: y_train}).to_csv(TRAIN, index=False)
        X_test.assign(**{TARGET: y_test}).to_csv(TEST, index=False)
        logging.info("Train : %s lignes | Test : %s lignes", len(X_train), len(X_test))

    @task
    def train_model():
        import joblib
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GridSearchCV
        from src.pipeline import FEATURES, TARGET, build_pipeline

        train = pd.read_csv(TRAIN)
        search = GridSearchCV(
            build_pipeline(LogisticRegression(max_iter=1000)),
            {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
            cv=5, scoring="f1_macro", n_jobs=-1,
        )
        search.fit(train[FEATURES], train[TARGET])
        joblib.dump(search.best_estimator_, MODEL)
        logging.info("Meilleurs paramètres : %s | F1 CV : %.3f", search.best_params_, search.best_score_)

    @task
    def evaluate_model():
        import joblib
        import pandas as pd
        from src.pipeline import FEATURES, TARGET, evaluate

        test = pd.read_csv(TEST)
        metrics = evaluate(joblib.load(MODEL), test[FEATURES], test[TARGET])
        metrics = {k: round(float(v), 4) for k, v in metrics.items()}
        METRICS.write_text(json.dumps(metrics, indent=2))
        logging.info("Métriques test : %s", metrics)
        if metrics["f1"] < MIN_F1:
            raise ValueError(f"F1 trop faible ({metrics['f1']}) : le modèle ne doit pas être utilisé")

    prepare_data() >> train_model() >> evaluate_model()


mental_health_pipeline()
