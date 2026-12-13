"""Evaluate the frozen seven-feature model once on the held-out seasons."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elo_features import build_elo_features
from form_features import add_form

DATA_PATH = ROOT / "data" / "processed" / "matches_clean.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "meta.json"
FEATURES_PATH = ROOT / "models" / "feature_columns.json"
TRAIN_SEASONS = [1415, 1516, 1617, 1718, 1819, 1920, 2021, 2122, 2223, 2324]
TEST_SEASONS = [2425, 2526]
CLASSES = ["A", "D", "H"]


def main():
    matches = pd.read_csv(DATA_PATH, parse_dates=["date"])
    features = add_form(build_elo_features(matches))
    features["season"] = pd.to_numeric(features["season"], errors="raise").astype(int)

    train = features[features["season"].isin(TRAIN_SEASONS)]
    test = features[features["season"].isin(TEST_SEASONS)]
    if train.empty or test.empty:
        raise RuntimeError("Обучающая или тестовая выборка пуста; проверьте коды сезонов.")

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    columns = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    if columns != meta["features"] or len(columns) != 7:
        raise RuntimeError("Метаданные и список семи признаков не совпадают.")

    model = joblib.load(MODEL_PATH)
    if list(model.classes_) != meta["classes"] or list(model.classes_) != CLASSES:
        raise RuntimeError("Порядок классов модели не совпадает с метаданными.")

    probabilities = model.predict_proba(test[columns])
    predictions = model.predict(test[columns])
    y_true = test["result"]
    model_scores = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, labels=CLASSES, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, probabilities, labels=CLASSES)),
        "confusion_matrix_A_D_H": confusion_matrix(y_true, predictions, labels=CLASSES).tolist(),
    }

    # Baseline probabilities are estimated only from the training period.
    frequencies = train["result"].value_counts(normalize=True)
    baseline_probabilities = [float(frequencies.get(label, 0.0)) for label in CLASSES]
    baseline_matrix = [baseline_probabilities] * len(test)
    baseline_predictions = ["H"] * len(test)
    baseline_scores = {
        "accuracy": float(accuracy_score(y_true, baseline_predictions)),
        "macro_f1": float(f1_score(y_true, baseline_predictions, labels=CLASSES, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, baseline_matrix, labels=CLASSES)),
    }

    report = {
        "training_matches": int(len(train)),
        "test_matches": int(len(test)),
        "test_seasons": TEST_SEASONS,
        "model": model_scores,
        "baseline_always_home": baseline_scores,
        "accuracy_at_least_50_percent": model_scores["accuracy"] >= 0.5,
        "beats_baseline_accuracy": model_scores["accuracy"] > baseline_scores["accuracy"],
        "beats_baseline_log_loss": model_scores["log_loss"] < baseline_scores["log_loss"],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if not all((report["accuracy_at_least_50_percent"],
                report["beats_baseline_accuracy"],
                report["beats_baseline_log_loss"])):
        raise SystemExit("Финальная модель не прошла один или несколько критериев качества.")


if __name__ == "__main__":
    main()
