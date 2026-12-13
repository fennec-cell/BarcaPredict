import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from model_utils import get_teams, predict_proba, load_model, load_metadata


def test_final_model():
    assert len(load_metadata()['features']) == 7
    assert load_model().n_features_in_ == 7


def test_prediction():
    assert {'Barcelona', 'Real Madrid'} <= set(get_teams())
    result = predict_proba('Barcelona', 'Real Madrid')
    assert set(result) == {'H', 'D', 'A'}
    assert all(0 <= p <= 1 for p in result.values())
    assert sum(result.values()) == pytest.approx(1)


def test_same_team():
    with pytest.raises(ValueError):
        predict_proba('Barcelona', 'Barcelona')
