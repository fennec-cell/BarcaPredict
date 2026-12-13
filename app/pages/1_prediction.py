import sys
from pathlib import Path

# Добавляем каталог app/ в путь, чтобы импортировать model_utils из любой страницы.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from model_utils import CLASS_LABELS, get_teams, model_available, predict_proba

st.title("⚽ Прогноз матча")
st.write("Выберите хозяев и гостей — модель оценит вероятности исхода матча Ла Лиги.")

if not model_available():
    st.error(
        "Не найдена итоговая модель или её метаданные. "
        "Проверьте наличие models/best_model.joblib, models/meta.json "
        "и models/feature_columns.json."
    )
    st.stop()

teams = get_teams()
if not teams:
    st.error("Не удалось загрузить список команд из истории матчей.")
    st.stop()

default_home = "Barcelona" if "Barcelona" in teams else teams[0]
default_away = "Real Madrid" if "Real Madrid" in teams else teams[min(1, len(teams) - 1)]

col_home, col_away = st.columns(2)
with col_home:
    home = st.selectbox("Хозяева", teams, index=teams.index(default_home))
with col_away:
    away = st.selectbox("Гости", teams, index=teams.index(default_away))

if home == away:
    st.warning("Хозяева и гости не могут быть одной командой. Выберите разные команды.")
elif st.button("Спрогнозировать", type="primary", use_container_width=True):
    try:
        result = predict_proba(home, away)
    except (ValueError, KeyError, FileNotFoundError) as error:
        st.error(f"Не удалось построить прогноз: {error}")
        st.stop()

    st.markdown(f"### {home} — {away}")
    order = ["H", "D", "A"]
    labels = [CLASS_LABELS[key] for key in order]
    values = [result[key] for key in order]

    # Числовая таблица и диаграмма позволяют сравнить все три исхода.
    probability_table = pd.DataFrame({
        "Исход": labels,
        "Вероятность": [f"{value:.1%}" for value in values],
    })
    st.dataframe(probability_table, hide_index=True, use_container_width=True)

    st.markdown("#### Вероятности исходов")
    chart = pd.DataFrame({"Вероятность": values}, index=labels)
    st.bar_chart(chart, y="Вероятность", use_container_width=True)

    best = max(order, key=lambda key: result[key])
    st.success(f"Наиболее вероятный исход: {CLASS_LABELS[best]} ({result[best]:.1%})")
    st.caption("Учебная модель, не предназначена для ставок.")

with st.expander("Как это работает?"):
    st.write(
        "Модель (логистическая регрессия) учитывает рейтинг Elo команд, форму за "
        "последние 5 матчей и среднюю разницу забитых и пропущенных мячей. "
        "Вероятности трёх исходов нормированы: их сумма равна 100%."
    )
