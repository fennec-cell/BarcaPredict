"""Общие утилиты BarcaPredict для итоговой семипризнаковой модели."""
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
META_PATH = ROOT / "models" / "meta.json"
FEATURES_PATH = ROOT / "models" / "feature_columns.json"
CLASS_LABELS = {"H": "Победа хозяев", "D": "Ничья", "A": "Победа гостей"}

@st.cache_data(show_spinner=False)
def load_metadata():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    features = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    if features != meta["features"] or len(features) != 7:
        raise ValueError("Список признаков модели не совпадает с метаданными")
    return meta

@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Не найдена модель: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    meta = load_metadata()
    if list(model.classes_) != meta["classes"]:
        raise ValueError("Классы модели не совпадают с meta.json")
    if list(getattr(model, "feature_names_in_", meta["features"])) != meta["features"]:
        raise ValueError("Признаки модели не совпадают с feature_columns.json")
    if getattr(model, "n_features_in_", 7) != 7:
        raise ValueError("Ожидалось ровно семь признаков")
    return model

def model_available():
    return MODEL_PATH.exists() and META_PATH.exists() and FEATURES_PATH.exists()

@st.cache_data(show_spinner=False)
def load_matches():
    return pd.read_csv(MATCHES_PATH, parse_dates=["date"])

@st.cache_data(show_spinner="Подготовка статистики команд...")
def load_state():
    matches = load_matches()
    elo_matches = build_elo_features(matches)
    return team_state(elo_matches)

def get_teams():
    return sorted(load_state())

def predict_proba(home, away):
    if home == away:
        raise ValueError("Выберите разные команды")
    model = load_model()
    meta = load_metadata()
    row = make_row(home, away, load_state())
    row = row[meta["features"]]
    probabilities = model.predict_proba(row)[0]
    result = {str(label): float(probability) for label, probability in zip(model.classes_, probabilities)}
    if set(result) != {"H", "D", "A"}:
        raise ValueError("Модель вернула неожиданный набор классов")
    if not all(0 <= value <= 1 for value in result.values()):
        raise ValueError("Модель вернула некорректные вероятности")
    if abs(sum(result.values()) - 1.0) > 1e-6:
        raise ValueError("Сумма вероятностей отличается от 100%")
    return result
