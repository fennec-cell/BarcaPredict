import pandas as pd
from pathlib import Path
from predict import build_state

SRC = "data/processed/matches_features.csv"
OUT = "data/processed/team_state.csv"


def team_state(matches):
    return build_state(matches)


def make_row(home, away, state):
    h = state[home]
    a = state[away]

    return pd.DataFrame([{
        "elo_diff": h["elo"] - a["elo"],
        "h_elo": h["elo"],
        "a_elo": a["elo"],
        "h_form": h["form"],
        "a_form": a["form"],
        "h_gd": h["gd"],
        "a_gd": a["gd"],
    }])


if __name__ == "__main__":
    matches = pd.read_csv(SRC)
    state = team_state(matches)

    table = pd.DataFrame.from_dict(
        state, orient="index"
    )

    table.index.name = "team"
    table = table.reset_index()

    Path(OUT).parent.mkdir(
        parents=True, exist_ok=True
    )

    table.to_csv(OUT, index=False)

    print("Количество команд:", len(table))
    print(table.head())
    print("Файл сохранён:", OUT)

    print("\nПример признаков для прогноза:")
    print(make_row("Barcelona", "Real Madrid", state))