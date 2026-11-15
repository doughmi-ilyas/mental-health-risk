"""Tests rapides du projet. Lancer depuis la racine :  python tests/test_project.py"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import FEATURES, TARGET, evaluate, load_data  # noqa: E402

model = joblib.load(ROOT / "models/best_model.joblib")
test = pd.read_csv(ROOT / "data/processed/test.csv")


def test_load_data_fixes_incoherences():
    X, y = load_data(ROOT / "data/raw/student_mental_health.csv")
    assert (X["Social_Media_Hours"].fillna(0) <= X["Screen_Time_Hours"]).all()
    assert list(X.columns) == FEATURES and set(y) == {0, 1, 2}


def test_model_handles_missing_and_extreme_values():
    student = test[FEATURES].iloc[[0]].copy()
    student["Sleep_Hours"] = float("nan")   # valeur manquante
    student["GPA"] = 99                      # valeur aberrante -> clippée par l'IQR
    assert model.predict(student)[0] in (0, 1, 2)


def test_model_quality():
    metrics = evaluate(model, test[FEATURES], test[TARGET])
    assert metrics["f1"] > 0.70 and metrics["recall_high"] > 0.75, metrics


def test_app_runs_and_predicts():
    app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()               # bouton "Prédire" du formulaire
    assert "Niveau de risque" in app.markdown[-1].value


def test_app_rejects_incoherent_input():
    app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60).run()
    inputs = {n.label: n for n in app.number_input}
    inputs["Social_Media_Hours"].set_value(10.0)
    inputs["Screen_Time_Hours"].set_value(5.0)
    app.button[0].click().run()
    assert "Erreur" in app.markdown[-1].value


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print("OK", name)
