import pandas as pd

def add_form(df, n=5):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    df["mid"] = df.index

    pts_h = df["result"].map({"H": 3, "D": 1, "A": 0})
    pts_a = df["result"].map({"H": 0, "D": 1, "A": 3})
    home = pd.DataFrame({"mid": df["mid"], "team": df["home"], "pts": pts_h,
                         "gd": df["home_goals"] - df["away_goals"]})
    away = pd.DataFrame({"mid": df["mid"], "team": df["away"], "pts": pts_a,
                         "gd": df["away_goals"] - df["home_goals"]})
    long = pd.concat([home, away]).sort_values("mid")

    g = long.groupby("team")
    for col, name in [("pts", "form"), ("gd", "gdf")]:
        long[name] = g[col].transform(
            lambda s: s.shift(1).rolling(n, min_periods=3).mean())

    f = long[["mid", "team", "form", "gdf"]]
    df = df.merge(f.rename(columns={"team": "home", "form": "h_form", "gdf": "h_gd"}),
                  on=["mid", "home"], how="left")
    df = df.merge(f.rename(columns={"team": "away", "form": "a_form", "gdf": "a_gd"}),
                  on=["mid", "away"], how="left")
    df["form_diff"] = (df["h_form"] - df["a_form"]).fillna(0)
    df["gd_diff"] = (df["h_gd"] - df["a_gd"]).fillna(0)
    return df.drop(columns="mid")
def add_goal_features(df, n=5):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(
        "date", kind="stable"
    ).reset_index(drop=True)

    df["mid"] = df.index

    home = pd.DataFrame({
        "mid": df["mid"],
        "team": df["home"],
        "gf": df["home_goals"],
        "ga": df["away_goals"]
    })

    away = pd.DataFrame({
        "mid": df["mid"],
        "team": df["away"],
        "gf": df["away_goals"],
        "ga": df["home_goals"]
    })

    long = pd.concat(
        [home, away]
    ).sort_values("mid")

    g = long.groupby("team")

    for col in ["gf", "ga"]:
        long[col + "5"] = g[col].transform(
            lambda s: s.shift(1).rolling(
                n, min_periods=3
            ).mean()
        )

    f = long[["mid", "team", "gf5", "ga5"]]

    df = df.merge(
        f.rename(columns={
            "team": "home",
            "gf5": "gf5_home",
            "ga5": "ga5_home"
        }),
        on=["mid", "home"],
        how="left"
    )

    df = df.merge(
        f.rename(columns={
            "team": "away",
            "gf5": "gf5_away",
            "ga5": "ga5_away"
        }),
        on=["mid", "away"],
        how="left"
    )

    return df.drop(columns="mid")
def add_venue_features(df, n=5):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(
        "date", kind="stable"
    ).reset_index(drop=True)

    home_pts = df["result"].map(
        {"H": 3, "D": 1, "A": 0}
    )

    away_pts = df["result"].map(
        {"H": 0, "D": 1, "A": 3}
    )

    home_gd = df["home_goals"] - df["away_goals"]
    away_gd = df["away_goals"] - df["home_goals"]

    df["home_form5"] = home_pts.groupby(
        df["home"]
    ).transform(
        lambda s: s.shift(1).rolling(
            n, min_periods=3
        ).mean()
    )

    df["away_form5"] = away_pts.groupby(
        df["away"]
    ).transform(
        lambda s: s.shift(1).rolling(
            n, min_periods=3
        ).mean()
    )

    df["home_gd5"] = home_gd.groupby(
        df["home"]
    ).transform(
        lambda s: s.shift(1).rolling(
            n, min_periods=3
        ).mean()
    )

    df["away_gd5"] = away_gd.groupby(
        df["away"]
    ).transform(
        lambda s: s.shift(1).rolling(
            n, min_periods=3
        ).mean()
    )

    return df
if __name__ == "__main__":
    df = pd.read_csv("data/processed/matches_elo.csv")
    out = add_form(df)
    out.to_csv("data/processed/matches_features.csv", index=False)
    print(out[["home", "away", "h_form", "form_diff"]].head(8))
