"""Pre-race features for the saved Milestone 1 model, computed from the Milestone 1 CSVs.

The code repeats the Milestone 1 notebook (base table, home-race mapping, build_features):
one row per (raceId, driverId); every history feature (circuit_fr_rate, team_form, driver_form)
uses races strictly before the scored race, so no result of the scored race reaches its own row.
Nothing is read from an exported feature table.
"""
import math
import re
import numpy as np
import pandas as pd

# name: (label, minimum, maximum, step, help). Ranges cover the values the computed features take from 2003 on.
INPUTS = {
    "grid": ("Starting grid position", 1, 24, 1, "1 = pole. A pit-lane start counts as the back of the grid."),
    "quali_eff": ("Qualifying position", 1, 24, 1, "Use the grid position if there was no qualifying."),
    "circuit_fr_rate": ("Circuit front-row rate", 0.3, 1.0, 0.01, "Milestone 1 circuit_fr_rate; typically 0.4 to 0.8."),
    "is_home": ("Home race (0 = no, 1 = yes)", 0, 1, 1, "1 if this is the driver's home race."),
    "team_form": ("Team recent form", 0.0, 0.65, 0.01, "Smoothed podium rate of the team's last races (about 0.06 to 0.61)."),
    "driver_form": ("Driver recent form", 0.0, 0.75, 0.01, "Smoothed podium rate of the driver's last races (about 0.05 to 0.70)."),
}
FEATURES = ["log_grid", "quali_eff", "grid_penalty", "circuit_fr_rate", "is_home", "team_form", "driver_form"]

NAT2COUNTRY = {
    "American": ["USA", "United States"], "Argentine": ["Argentina"], "Argentinian": ["Argentina"], "Australian": ["Australia"],
    "Austrian": ["Austria"], "Belgian": ["Belgium"], "Brazilian": ["Brazil"], "British": ["UK", "United Kingdom"],
    "Canadian": ["Canada"], "Chinese": ["China"], "Dutch": ["Netherlands"], "French": ["France"], "German": ["Germany"],
    "Hungarian": ["Hungary"], "Indian": ["India"], "Italian": ["Italy"], "Japanese": ["Japan"],
    "Korean": ["Korea", "South Korea"], "Malaysian": ["Malaysia"], "Mexican": ["Mexico"], "Monegasque": ["Monaco"],
    "Moroccan": ["Morocco"], "Portuguese": ["Portugal"], "Russian": ["Russia"], "South African": ["South Africa"],
    "Spanish": ["Spain"], "Swedish": ["Sweden"], "Swiss": ["Switzerland"], "Turkish": ["Turkey"], "Emirati": ["UAE"],
    "Azerbaijani": ["Azerbaijan"], "Bahraini": ["Bahrain"], "Qatari": ["Qatar"], "Saudi": ["Saudi Arabia"],
    "Singaporean": ["Singapore"],
}
# Rebrands of the same team, so a team's form carries across name changes (as in Milestone 1).
LINEAGE = {
    "Force India": "Aston Martin (ex-Force India)", "Racing Point": "Aston Martin (ex-Force India)",
    "Aston Martin": "Aston Martin (ex-Force India)", "Toro Rosso": "RB (ex-Toro Rosso)", "AlphaTauri": "RB (ex-Toro Rosso)",
    "RB F1 Team": "RB (ex-Toro Rosso)", "Lotus F1": "Alpine (ex-Renault)", "Renault": "Alpine (ex-Renault)",
    "Alpine F1 Team": "Alpine (ex-Renault)", "Sauber": "Sauber (incl. Alfa Romeo)", "Alfa Romeo": "Sauber (incl. Alfa Romeo)",
    "Jordan": "Aston Martin (ex-Force India)", "MF1": "Aston Martin (ex-Force India)",
    "Spyker MF1": "Aston Martin (ex-Force India)", "Spyker": "Aston Martin (ex-Force India)",
    "Minardi": "RB (ex-Toro Rosso)", "Benetton": "Alpine (ex-Renault)", "BMW Sauber": "Sauber (incl. Alfa Romeo)",
    "BAR": "Mercedes", "Honda": "Mercedes", "Brawn": "Mercedes", "Stewart": "Red Bull", "Jaguar": "Red Bull",
    "Marussia": "Marussia", "Manor Marussia": "Marussia", "Virgin": "Marussia",
}
TRAIN_END, VAL_END = 2017, 2021  # Milestone 1 split


def model_row(v):
    """Turn the form values into the exact columns the model was trained on."""
    return {"log_grid": math.log(v["grid"]), "quali_eff": v["quali_eff"], "grid_penalty": v["grid"] - v["quali_eff"],
            "circuit_fr_rate": v["circuit_fr_rate"], "is_home": v["is_home"], "team_form": v["team_form"],
            "driver_form": v["driver_form"]}


def is_home(nat, country):
    toks = re.split(r"\s*[-/]\s*", str(nat))  # dual nationalities, e.g. "American-Italian"
    return int(any(country in NAT2COUNTRY.get(t.strip(), []) for t in toks))


def prior_rate(df, num, den, default):
    g = df.groupby("race_idx")[[num, den]].sum().sort_index()
    return ((g[num].cumsum() - g[num]) / (g[den].cumsum() - g[den])).fillna(default)


def build_features(d, order, w_team=6, w_drv=5, k_team=10, k_drv=3, k_circ=10):
    d = d.merge(order, on="raceId", how="left")
    d["field"] = d.groupby("raceId")["driverId"].transform("size")
    d["prior"] = 3 / d["field"]
    d["team_key"] = d["constructor_name"].map(LINEAGE).fillna(d["constructor_name"])
    d["grid_eff"] = np.where(d.grid > 0, d.grid, d.field)
    d["log_grid"] = np.log(d.grid_eff)
    d["quali_eff"] = d.quali_pos.fillna(d.grid_eff)
    d["grid_penalty"] = d.grid_eff - d.quali_eff
    d["front_row"] = (d.grid_eff <= 2).astype(int)

    fr = (d[d.front_row == 1].groupby(["circuitId", "race_idx"]).agg(fr_n=("podium", "size"), fr_pod=("podium", "sum"))
          .reset_index().sort_values(["circuitId", "race_idx"]))
    fr["c_n"] = fr.groupby("circuitId")["fr_n"].cumsum() - fr["fr_n"]      # earlier races only
    fr["c_p"] = fr.groupby("circuitId")["fr_pod"].cumsum() - fr["fr_pod"]
    fr["g"] = fr["race_idx"].map(prior_rate(fr, "fr_pod", "fr_n", 0.7))
    fr["circuit_fr_rate"] = (fr.c_p + k_circ * fr.g) / (fr.c_n + k_circ)
    d = d.merge(fr[["circuitId", "race_idx", "circuit_fr_rate"]], on=["circuitId", "race_idx"], how="left")
    d["circuit_fr_rate"] = d["circuit_fr_rate"].fillna(0.7)

    t = (d.groupby(["team_key", "race_idx"]).agg(n=("podium", "size"), pod=("podium", "sum"))
         .reset_index().sort_values(["team_key", "race_idx"]))
    roll = lambda col, w: t.groupby("team_key")[col].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum()).fillna(0)
    t["n_f"], t["pod_f"] = roll("n", w_team), roll("pod", w_team)
    d = d.merge(t[["team_key", "race_idx", "n_f", "pod_f"]], on=["team_key", "race_idx"], how="left")
    d["team_form"] = (d.pod_f + k_team * d.prior) / (d.n_f + k_team)

    d = d.sort_values(["driverId", "race_idx"])
    gb = d.groupby("driverId")["podium"]
    pw = gb.transform(lambda s: s.shift(1).rolling(w_drv, min_periods=1).sum()).fillna(0)
    nw = gb.transform(lambda s: s.shift(1).rolling(w_drv, min_periods=1).count()).fillna(0)
    d["driver_form"] = (pw + k_drv * d.prior) / (nw + k_drv)
    return d.sort_values(["race_idx", "driverId"]).reset_index(drop=True)


class FeatureStore:
    def __init__(self, data_dir="data"):
        read = lambda n: pd.read_csv(f"{data_dir}/{n}.csv", na_values=["\\N", ""], keep_default_na=False)
        self.races, self.results = read("races"), read("results")
        circuits, drivers, constructors, qualifying = read("circuits"), read("drivers"), read("constructors"), read("qualifying")

        res = self.results.copy()  # one row per (race, driver): keep the best classified shared drive
        for c in ("position", "grid", "positionOrder", "points", "laps"):
            res[c] = pd.to_numeric(res[c], errors="coerce")
        res = res.sort_values(["raceId", "driverId", "positionOrder", "laps", "resultId"],
                              ascending=[True, True, True, False, True])
        res = res.drop_duplicates(["raceId", "driverId"], keep="first").sort_values("resultId").reset_index(drop=True)
        res["podium"] = (res["positionOrder"] <= 3).astype(int)  # the label; only earlier races feed any feature

        rc = self.races[["raceId", "year", "round", "circuitId", "name"]].rename(columns={"name": "race_name"})
        ci = circuits[["circuitId", "name", "country"]].rename(columns={"name": "circuit_name", "country": "circuit_country"})
        qa = qualifying[["raceId", "driverId", "position"]].rename(columns={"position": "quali_pos"})
        qa["quali_pos"] = pd.to_numeric(qa["quali_pos"], errors="coerce")
        qa = qa.sort_values(["raceId", "driverId", "quali_pos"]).drop_duplicates(["raceId", "driverId"])
        base = (res[["raceId", "driverId", "constructorId", "grid", "positionOrder", "podium"]]
                .merge(rc, on="raceId", how="left").merge(ci, on="circuitId", how="left")
                .merge(qa, on=["raceId", "driverId"], how="left")
                .merge(drivers[["driverId", "nationality"]], on="driverId", how="left")
                .merge(constructors[["constructorId", "name"]].rename(columns={"name": "constructor_name"}),
                       on="constructorId", how="left"))
        pairs = base[["nationality", "circuit_country"]].drop_duplicates().copy()
        pairs["is_home"] = [is_home(n, c) for n, c in zip(pairs.nationality, pairs.circuit_country)]
        base = base.merge(pairs, on=["nationality", "circuit_country"], how="left")
        base["is_home"] = base.is_home.fillna(0).astype(int)

        order = self.races[["raceId", "year", "round"]].sort_values(["year", "round"]).reset_index(drop=True)
        order["race_idx"] = np.arange(len(order))
        feat = build_features(base.drop(columns=["year", "round"]), order[["raceId", "round", "race_idx"]])
        feat["year"] = feat["raceId"].map(self.races.set_index("raceId")["year"])

        cov = base.groupby("year")["quali_pos"].apply(lambda s: s.notna().mean())  # same START_YEAR rule as Milestone 1
        bad = cov[cov < 0.9]
        start = int(bad.index.max()) + 1 if len(bad) else int(cov.index.min())
        feat["split"] = np.select([feat.year < start, feat.year <= TRAIN_END, feat.year <= VAL_END],
                                  ["warmup", "train", "val"], "test")
        feat["grid"] = feat["grid_eff"].round().astype(int)
        feat["quali_eff"] = feat["quali_eff"].round().astype(int)
        self.table = feat.merge(self.races[["raceId", "date"]], on="raceId").sort_values(["race_idx", "driverId"])

    def background(self, n=100):
        """The Milestone 1 SHAP reference: 100 training rows sampled with seed 42."""
        from sklearn.utils import resample
        train = self.table[self.table["split"] == "train"].sort_values(["race_idx", "driverId"])[FEATURES]
        return resample(train, n_samples=n, random_state=42, replace=False)

    def compute(self, driver_id, race_id):
        """Return (form values, race information) for a race in the data."""
        race = self.races[self.races["raceId"] == race_id].iloc[0]
        rows = self.table[self.table["raceId"] == race_id]
        own = rows[rows["driverId"] == driver_id]
        result = self.results[(self.results["raceId"] == race_id) & (self.results["driverId"] == driver_id)]
        earlier = self.table[(self.table["driverId"] == driver_id) & (self.table["race_idx"] < (rows["race_idx"].iloc[0] if len(rows) else 10**9))]
        values, constructor = {}, None
        if len(own):
            row = own.iloc[0]
            values = {k: float(row[k]) for k in INPUTS}
            constructor = int(row["constructorId"])
        else:  # the driver did not enter this race: defaults from earlier information only
            if len(rows):
                values["circuit_fr_rate"] = float(rows.iloc[0]["circuit_fr_rate"])
            if len(earlier):
                last = earlier.iloc[-1]
                values.update(team_form=float(last["team_form"]), driver_form=float(last["driver_form"]))
                constructor = int(last["constructorId"])
        info = {"driver_id": driver_id, "constructor_id": constructor, "circuit_id": int(race["circuitId"]),
                "date": str(race["date"]),
                "actual_finish": int(result.iloc[0]["positionOrder"]) if len(result) else None}
        return values, info


def validate(values):
    errors = []
    for name, (label, low, high, step, _) in INPUTS.items():
        v = values.get(name)
        if v is None:
            errors.append(f"{label} is missing.")
        elif not low <= v <= high or (isinstance(step, int) and v != int(v)):
            errors.append(f"{label} must be {'a whole number ' if isinstance(step, int) else ''}between {low} and {high}.")
    return errors