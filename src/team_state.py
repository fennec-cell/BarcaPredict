"""Build current team features for the seven-feature BarcaPredict model.

All state values are calculated from completed matches only. For each match,
the Elo values are updated after the result, and form/goal-difference history
is appended after the match. The returned state can therefore be used for the
next match without leaking its result.
"""
from collections import defaultdict
from typing import Dict

import pandas as pd

from elo import elo_update

START_ELO = 1500.0
HOME_ADVANTAGE = 100
ELO_K = 20
FORM_WINDOW = 5
MIN_FORM_MATCHES = 3

REQUIRED_COLUMNS = {
    "date", "home", "away", "home_goals", "away_goals", "result"
}


def team_state(matches: pd.DataFrame) -> Dict[str, dict]:
    """Return each team's latest Elo, average points and goal difference.

    Form and goal difference use the previous five appearances, matching
    src/form_features.py. They remain NaN until a team has at least three
    completed matches, so the fitted model's imputer handles early history.
    """
    missing = REQUIRED_COLUMNS.difference(matches.columns)
    if missing:
        raise ValueError(f"В таблице матчей отсутствуют колонки: {sorted(missing)}")

    df = matches.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.sort_values("date", kind="stable")

    ratings = defaultdict(lambda: START_ELO)
    history = defaultdict(list)

    for row in df.itertuples(index=False):
        home, away = str(row.home), str(row.away)
        result = str(row.result)
        if result not in {"H", "D", "A"}:
            raise ValueError(f"Неизвестный результат матча: {result}")

        home_goals, away_goals = int(row.home_goals), int(row.away_goals)
        home_points = 3 if home_goals > away_goals else (1 if home_goals == away_goals else 0)
        away_points = 3 if away_goals > home_goals else (1 if home_goals == away_goals else 0)

        # The result is applied only after the current match has been observed.
        ratings[home], ratings[away] = elo_update(
            ratings[home],
            ratings[away],
            result,
            k=ELO_K,
            home_adv=HOME_ADVANTAGE,
        )
        history[home].append((home_points, home_goals - away_goals))
        history[away].append((away_points, away_goals - home_goals))

    state = {}
    for team in ratings:
        recent = history[team][-FORM_WINDOW:]
        if len(recent) >= MIN_FORM_MATCHES:
            form = sum(points for points, _ in recent) / len(recent)
            goal_difference = sum(gd for _, gd in recent) / len(recent)
        else:
            form = float("nan")
            goal_difference = float("nan")

        state[team] = {
            "elo": float(ratings[team]),
            "form": float(form),
            "gd": float(goal_difference),
            "matches_played": len(history[team]),
        }
    return state


def make_row(home: str, away: str, state: Dict[str, dict]) -> pd.DataFrame:
    """Create one model input row in the canonical seven-feature format."""
    if home == away:
        raise ValueError("Выберите разные команды")
    if home not in state:
        raise KeyError(f"Нет истории матчей для команды: {home}")
    if away not in state:
        raise KeyError(f"Нет истории матчей для команды: {away}")

    h, a = state[home], state[away]
    return pd.DataFrame([{
        "elo_diff": h["elo"] - a["elo"],
        "h_elo": h["elo"],
        "a_elo": a["elo"],
        "h_form": h["form"],
        "a_form": a["form"],
        "h_gd": h["gd"],
        "a_gd": a["gd"],
    }])
