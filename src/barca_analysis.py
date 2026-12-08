from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("reports/barca_predictions_test.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

df["barca_win_prob"] = df["prob_H"].where(
    df["home"] == "Barcelona",
    df["prob_A"]
)

plt.figure(figsize=(14, 6))

plt.plot(
    df["date"],
    df["barca_win_prob"],
    color="royalblue",
    marker="o",
    markersize=3,
    label="Вероятность победы Барселоны"
)

plt.axhline(
    0.5,
    color="gray",
    linestyle="--",
    label="Уровень 50%"
)

plt.title("Вероятность победы Барселоны по матчам")
plt.xlabel("Дата матча")
plt.ylabel("Вероятность победы")
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

plt.savefig(
    "reports/figures/barca_win_probability.png",
    dpi=150
)

plt.close()

print("Количество матчей:", len(df))
print("График успешно сохранён!")