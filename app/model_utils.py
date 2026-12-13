from pathlib import Path
import sys
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elo_features import build_elo_features
from team_state import team_state, make_row

MODEL_PATH = ROOT / "models" / "best_model.joblib"
MATCHES_PATH = ROOT / "data" / "processed" / "matches_clean.csv"
CLASS_LABELS = {"H": "Победа хозяев", "D": "Ничья", "A": "Победа гостей"}

@st.cache_data(show_spinner=False)
def load_metadata():
    meta = json.loads((ROOT / "models/meta.json").read_text(encoding="utf-8"))
    columns = json.loads((ROOT / "models/feature_columns.json").read_text(encoding="utf-8"))
    if columns != meta["features"]:
        raise ValueError("Несовпадение списка признаков")
    return meta

@st.cache_resource(show_spinner=False)
def load_model():
    model = joblib.load(MODEL_PATH)
    meta = load_metadata()
    if list(model.classes_) != meta["classes"]:
        raise ValueError("Несовпадение классов модели")
    if list(getattr(model, "feature_names_in_", meta["features"])) != meta["features"]:
        raise ValueError("Несовпадение признаков модели")
    return model

def model_available():
    return MODEL_PATH.exists()

@st.cache_data(show_spinner=False)
def load_matches():
    return pd.read_csv(MATCHES_PATH, parse_dates=["date"])

@st.cache_data(show_spinner=False)
def load_state():
    return team_state(build_elo_features(load_matches()))

def get_teams():
    return sorted(load_state())

def predict_proba(home, away):
    if home == away:
        raise ValueError("Выберите разные команды")
    model = load_model()
    row = make_row(home, away, load_state())[load_metadata()["features"]]
    result = dict(zip(model.classes_, map(float, model.predict_proba(row)[0])))
    if set(result) != {"H", "D", "A"} or not all(0 <= p <= 1 for p in result.values()) or abs(sum(result.values()) - 1) > 1e-6:
        raise ValueError("Некорректные вероятности")
    return result
