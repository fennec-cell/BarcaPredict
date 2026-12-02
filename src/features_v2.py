import pandas as pd

from features import build_features, check_features
from form_features import add_venue_features

SRC = "data/processed/matches_clean.csv"
OUT = "data/processed/features_v2.csv"

VENUE_FEATURES = [
    "home_form5",
    "away_form5",
    "home_gd5",
    "away_gd5",
]


def build_features_v2(matches):
    features = build_features(matches)
    features = add_venue_features(features)
    return features


if __name__ == "__main__":
    matches = pd.read_csv(SRC)
    features = build_features_v2(matches)

    check_features(features, len(matches))

    features.to_csv(OUT, index=False)

    print("Таблица второй версии создана")
    print("Количество строк:", len(features))
    print("Количество столбцов:", len(features.columns))
    print("Путь:", OUT)

    print("\nНовые признаки:")
    print(features[VENUE_FEATURES].head(15))

    print("\nПропуски:")
    print(features[VENUE_FEATURES].isna().sum())