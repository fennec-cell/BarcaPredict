import pandas as pd
import pytest

from team_state import make_row, team_state


def sample_matches():
    rows = [
        ("2024-01-01", "Barcelona", "A", 2, 0, "H"),
        ("2024-01-02", "B", "Real Madrid", 1, 1, "D"),
        ("2024-01-03", "Barcelona", "B", 1, 0, "H"),
        ("2024-01-04", "Real Madrid", "Barcelona", 0, 2, "A"),
        ("2024-01-05", "Barcelona", "A", 1, 1, "D"),
        ("2024-01-06", "B", "Barcelona", 0, 1, "A"),
    ]
    return pd.DataFrame(
        rows,
        columns=["date", "home", "away", "home_goals", "away_goals", "result"],
    )


def test_team_state_contains_only_known_teams_and_latest_values():
    state = team_state(sample_matches())
    assert {"Barcelona", "A", "B", "Real Madrid"} == set(state)
    assert state["Barcelona"]["matches_played"] == 4
    assert state["Barcelona"]["elo"] != 1500


def test_form_uses_last_five_completed_appearances():
    state = team_state(sample_matches())
    # Barcelona's completed outcomes: W, W, L, W -> points 3, 3, 0, 3.
    assert state["Barcelona"]["form"] == pytest.approx(2.25)
    # Goal differences: +2, +1, -2, +1.
    assert state["Barcelona"]["gd"] == pytest.approx(0.5)


def test_make_row_has_exactly_seven_features_in_model_order():
    state = team_state(sample_matches())
    row = make_row("Barcelona", "Real Madrid", state)
    assert list(row.columns) == [
        "elo_diff", "h_elo", "a_elo", "h_form", "a_form", "h_gd", "a_gd"
    ]
    assert row.shape == (1, 7)


def test_make_row_rejects_same_team_and_unknown_team():
    state = team_state(sample_matches())
    with pytest.raises(ValueError):
        make_row("Barcelona", "Barcelona", state)
    with pytest.raises(KeyError):
        make_row("Barcelona", "Unknown", state)


def test_early_form_is_missing_for_model_imputer():
    state = team_state(sample_matches().iloc[:2])
    assert pd.isna(state["Barcelona"]["form"])
    assert pd.isna(state["Barcelona"]["gd"])
