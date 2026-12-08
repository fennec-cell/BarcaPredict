import numpy as np
from team_state import make_row


def test_make_row_columns():
    state = {
        "A": {"elo": 1600, "form": 2.4, "gd": 1.2},
        "B": {"elo": 1500, "form": 1.2, "gd": -0.4},
    }

    row = make_row("A", "B", state)

    assert list(row.columns) == [
        "elo_diff",
        "h_elo",
        "a_elo",
        "h_form",
        "a_form",
        "h_gd",
        "a_gd",
    ]

    assert row.shape == (1, 7)


def test_make_row_values():
    state = {
        "A": {"elo": 1600, "form": 2.4, "gd": 1.2},
        "B": {"elo": 1500, "form": 1.2, "gd": -0.4},
    }

    row = make_row("A", "B", state)

    assert np.allclose(
        row.iloc[0].values,
        [100, 1600, 1500, 2.4, 1.2, 1.2, -0.4]
    )

def test_make_row_historical_match():
    from pathlib import Path
    import pandas as pd
    import numpy as np
    import pytest
    from team_state import team_state, make_row

    path = Path("data/processed/matches_features.csv")

    if not path.exists():
        pytest.skip("Features CSV not found")

    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(
        "date", kind="stable"
    ).reset_index(drop=True)

    cols = [
        "elo_diff",
        "h_elo",
        "a_elo",
        "h_form",
        "a_form",
        "h_gd",
        "a_gd",
    ]

    checked = 0

    for k in range(300, len(df), 150):
        history = df.iloc[:k]
        match = df.iloc[k]

        state = team_state(history)

        home = match["home"]
        away = match["away"]

        played = pd.concat([
            history["home"],
            history["away"]
        ]).value_counts()

        if home not in state or away not in state:
            continue

        if played.get(home, 0) < 5:
            continue

        if played.get(away, 0) < 5:
            continue

        row = make_row(home, away, state)

        expected = match[cols].to_numpy(dtype=float)
        actual = row[cols].iloc[0].to_numpy(dtype=float)

        assert np.allclose(
            actual, expected, atol=1e-6, rtol=0
        )

        checked += 1

    assert checked > 0