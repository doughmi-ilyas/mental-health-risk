import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import LABELS, ORDINAL_COLS  # noqa: E402

NUM_INPUTS = {
    "Age": (16, 40, 21),
    "Year_of_Study": (1, 5, 2),
    "Sleep_Hours": (0.0, 12.0, 6.7),
    "Study_Hours_Per_Week": (0.0, 80.0, 20.0),
    "GPA": (0.0, 4.0, 2.6),
    "Social_Media_Hours": (0.0, 24.0, 6.0),
    "Screen_Time_Hours": (0.0, 24.0, 8.5),
    "Financial_Stress": (0.0, 10.0, 6.0),
    "Family_Support": (0.0, 10.0, 6.5),
    "Attendance_Rate": (0.0, 100.0, 85.0),
}
CHOICES = {**ORDINAL_COLS, "Gender": ["Female", "Male", "Non-binary"]}

st.title("Tester un étudiant")
st.write("Projet pédagogique : ce modèle n'est pas un outil de diagnostic.")

model = joblib.load(ROOT / "models/best_model.joblib")

with st.form("student"):
    student = {}
    for col, (low, high, default) in NUM_INPUTS.items():
        student[col] = st.number_input(col, min_value=low, max_value=high, value=default)
    for col, options in CHOICES.items():
        student[col] = st.selectbox(col, options)
    submitted = st.form_submit_button("Prédire")

if submitted:
    if student["Social_Media_Hours"] > student["Screen_Time_Hours"]:
        st.write("Erreur : le temps sur les réseaux sociaux ne peut pas dépasser le temps d'écran.")
    else:
        prediction = model.predict(pd.DataFrame([student]))[0]
        st.write(f"Niveau de risque : {LABELS[prediction]}")
