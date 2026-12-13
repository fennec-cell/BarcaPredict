import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import model_utils


def test_deployed_model_prediction_contract():
    """Integration checks for T2, T3, T4, T5 and T6 using the real app utility."""
    assert model_utils.model_available()

    teams = model_utils.get_teams()
    assert "Barcelona" in teams
    assert "Real Madrid" in teams

    started = time.perf_counter()
    first = model_utils.predict_proba("Barcelona", "Real Madrid")
    elapsed = time.perf_counter() - started

    assert set(first) == {"H", "D", "A"}
    assert all(0.0 <= probability <= 1.0 for probability in first.values())
    assert sum(first.values()) == pytest.approx(1.0, abs=0.001)
    assert elapsed <= 3.0, f"Первый прогноз занял {elapsed:.3f} с"

    second = model_utils.predict_proba("Barcelona", "Real Madrid")
    for outcome in first:
        assert first[outcome] == pytest.approx(second[outcome], abs=1e-12)

    with pytest.raises(ValueError, match="разные команды"):
        model_utils.predict_proba("Barcelona", "Barcelona")
