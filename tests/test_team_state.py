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