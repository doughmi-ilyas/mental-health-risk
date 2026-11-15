"""Code partagé par les notebooks, le DAG Airflow et l'application Streamlit."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "Mental_Health_Risk"
LABELS = ["Low", "Medium", "High"]  # 0, 1, 2

NUM_COLS = ["Age", "Year_of_Study", "Sleep_Hours", "Study_Hours_Per_Week", "GPA",
            "Social_Media_Hours", "Screen_Time_Hours", "Financial_Stress",
            "Family_Support", "Attendance_Rate"]
# Variables catégorielles avec un ordre naturel -> encodage ordinal
ORDINAL_COLS = {
    "Physical_Activity": ["Low", "Moderate", "High"],
    "Diet_Quality": ["Poor", "Average", "Good"],
    "Part_Time_Job": ["No", "Yes"],
    "Previous_Mental_Health_History": ["No", "Yes"],
}
# Variable catégorielle sans ordre -> One-Hot
NOMINAL_COLS = ["Gender"]
FEATURES = NUM_COLS + list(ORDINAL_COLS) + NOMINAL_COLS


def load_data(path):
    """Charge le CSV brut, corrige les incohérences et renvoie X, y (y : 0=Low, 1=Medium, 2=High)."""
    df = pd.read_csv(path)
    # Le temps d'écran total ne peut pas être inférieur au temps passé sur les réseaux sociaux
    df["Screen_Time_Hours"] = df[["Screen_Time_Hours", "Social_Media_Hours"]].max(axis=1)
    y = df[TARGET].map({label: i for i, label in enumerate(LABELS)})
    return df[FEATURES], y


class IQRClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Ramène les valeurs aberrantes dans [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
    Les bornes sont apprises sur le train uniquement (pas de data leakage)."""

    def fit(self, X, y=None):
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        self.low_ = q1 - 1.5 * (q3 - q1)
        self.high_ = q3 + 1.5 * (q3 - q1)
        self.n_features_in_ = X.shape[1]  # requis par get_feature_names_out
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)


def build_preprocessor():
    """Imputation + outliers + encodage + standardisation, colonne par colonne."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # médiane : robuste aux valeurs extrêmes
        ("outliers", IQRClipper()),
        ("scale", StandardScaler()),
    ])
    ordinal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),  # mode : seule option pour du texte
        ("encode", OrdinalEncoder(categories=list(ORDINAL_COLS.values()))),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_COLS),
        ("ord", ordinal, list(ORDINAL_COLS)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), NOMINAL_COLS),
    ])


def build_pipeline(model):
    """Pipeline complet : prétraitement + modèle. Tout est appris sur le train seulement."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def evaluate(model, X, y):
    """Métriques sur un jeu de données (moyenne macro = chaque classe compte autant)."""
    y_pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, average="macro"),
        "recall": recall_score(y, y_pred, average="macro"),
        "f1": f1_score(y, y_pred, average="macro"),
        "recall_high": recall_score(y, y_pred, labels=[2], average="macro"),
        "roc_auc": roc_auc_score(y, model.predict_proba(X), multi_class="ovr"),
    }
