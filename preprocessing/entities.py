"""Entity extraction from the Milestone 1 CSVs, plus the session cache merge."""
import difflib
import re
import unicodedata
import pandas as pd

CONSTRUCTOR_ALIASES = {"redbull": "Red Bull", "mercedes amg": "Mercedes", "merc": "Mercedes", "rb": "RB F1 Team",
                       "aston": "Aston Martin", "alpine": "Alpine F1 Team", "alfa": "Alfa Romeo", "haas": "Haas F1 Team",
                       "toro rosso": "Toro Rosso", "alpha tauri": "AlphaTauri"}
CIRCUIT_ALIASES = {"spa": 13, "interlagos": 18, "cota": 69}
# Surnames or places that are also ordinary English words.
STOP_SURNAMES = {"may", "day", "best", "love", "hall", "life", "race", "pole", "driver", "grid", "will", "gain", "stop"}

FIELDS = ["driver_id", "driver_name", "driver_id_2", "driver_name_2", "constructor_id", "constructor_name",
          "circuit_id", "circuit_name", "race_id", "race_name", "year", "start_year", "end_year", "grid", "quali"]
PRIORITY_CIRCUIT_ALIASES = {"barcelona": 4, "catalunya": 4}

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s)


def has(phrase, text):
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


class EntityExtractor:
    def __init__(self, data_dir="data"):
        read = lambda n: pd.read_csv(f"{data_dir}/{n}.csv")
        self.drivers, self.constructors = read("drivers"), read("constructors")
        self.circuits, self.races = read("circuits"), read("races")
        self.recent = read("results").groupby("driverId")["raceId"].max().to_dict()

    def extract(self, text, pending_surname=None):
        t = norm(text)
        found = dict.fromkeys(FIELDS)
        clarification = None

        for key, pattern in (("grid", r"(?:starting|starts|grid|from)\s*(?:position\s*)?p?\s*(\d{1,2})\b|\bp(\d{1,2})\b"),
                             ("quali", r"qualif\w*\s*(?:position\s*)?p?\s*(\d{1,2})\b")):
            m = re.search(pattern, t)
            if m:
                found[key] = int(next(g for g in m.groups() if g))

        years = [int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", t)]
        if len(years) >= 2:
            found["start_year"], found["end_year"] = min(years), max(years)
        elif years:
            # An open-ended period: "before 2020" stops at 2019, "since 2018" includes 2018.
            y = years[0]
            bound = re.search(rf"\b(before|prior to|after|since|from|until|till|up to)\s+(?:the\s+)?{y}\b(\s+onwards?)?", t)
            word = bound and bound.group(1)
            if word in ("before", "prior to"):
                found["end_year"] = y - 1
            elif word in ("until", "till", "up to"):
                found["end_year"] = y
            elif word == "after":
                found["start_year"] = y + 1
            elif word == "since" or (word == "from" and bound.group(2)):
                found["start_year"] = y
            else:
                found["year"] = y

        hits = []  # (position in text, driverId, name)
        by_surname = {}
        rest = t  # text without full names, so "George Russell" does not also match a "George"
        for r in self.drivers.itertuples():
            full = norm(f"{r.forename} {r.surname}")
            if has(full, t):
                rest = rest.replace(full, " | ")
        for r in self.drivers.itertuples():
            full, sur = norm(f"{r.forename} {r.surname}"), norm(r.surname)
            name = f"{r.forename} {r.surname}"
            if has(full, t):
                hits.append((t.find(full), r.driverId, name))
            elif len(sur) >= 3 and sur not in STOP_SURNAMES and has(sur, rest):
                by_surname.setdefault(sur, []).append((r.driverId, name, norm(r.forename)))
        for sur, group in by_surname.items():
            if any(norm(n).endswith(sur) for _, _, n in hits):
                continue
            if len(group) > 1:
                # Reply to "which Schumacher?" may be just the first name.
                recent_last = sorted(group, key=lambda g: self.recent.get(g[0], 0), reverse=True)
                names = ", ".join(g[1] for g in recent_last)
                clarification = f"More than one driver is called {sur.title()} ({names}). Which one do you mean?"
            else:
                hits.append((t.find(sur), group[0][0], group[0][1]))
        if not hits and not clarification and not pending_surname:
            # A bare first name ("what about Mick") names a driver when only one driver has that first name.
            counts = self.drivers.assign(f=self.drivers.forename.map(norm)).groupby("f").driverId.count()
            for tok in dict.fromkeys(re.findall(r"[a-z]+", t)):
                if len(tok) >= 4 and counts.get(tok) == 1 and tok not in STOP_SURNAMES:
                    r = self.drivers[self.drivers.forename.map(norm) == tok].iloc[0]
                    hits.append((t.find(tok), r.driverId, f"{r.forename} {r.surname}"))
                    break
        if pending_surname:
            # A reply to "which Hamilton?" is read first as a first name of that surname ("Lewis" is not Jackie Lewis).
            picked = [(0, r.driverId, f"{r.forename} {r.surname}") for r in self.drivers.itertuples()
                      if norm(r.surname) == pending_surname and difflib.get_close_matches(norm(r.forename), t.split(), cutoff=0.8)]
            if picked:
                hits, clarification = picked[:1], None
        for suffix, (_, did, name) in zip(("", "_2"), sorted(hits)):
            found[f"driver_id{suffix}"], found[f"driver_name{suffix}"] = int(did), name

        search = t
        for alias, canonical in CONSTRUCTOR_ALIASES.items():
            if has(alias, t):
                search += f" | {norm(canonical)}"
        matches = [r for r in self.constructors.itertuples() if has(norm(r.name), search)]
        if matches:
            best = max(matches, key=lambda r: len(str(r.name)))
            found["constructor_id"], found["constructor_name"] = int(best.constructorId), best.name

        # Grand Prix name -> race (needs a year) and circuit.
        for name in sorted(self.races["name"].unique(), key=len, reverse=True):
            short = norm(name).replace(" grand prix", "")
            if has(norm(name), t) or has(f"{short} gp", t):
                found["race_name"] = name
                break

        for alias, cid in PRIORITY_CIRCUIT_ALIASES.items():  # "Barcelona" means the modern Catalunya circuit
            if has(alias, rest):
                found["circuit_id"] = cid
                found["circuit_name"] = self.circuits.set_index("circuitId").loc[cid, "name"]
        for r in self.circuits.itertuples():
            if found["circuit_id"]:
                break
            if has(norm(r.name), rest) or has(norm(r.location), rest) or has(norm(r.circuitRef).replace("_", " "), rest):
                found["circuit_id"], found["circuit_name"] = int(r.circuitId), r.name
                break
        if not found["circuit_id"]:
            for alias, cid in CIRCUIT_ALIASES.items():
                if has(alias, t):
                    found["circuit_id"] = cid
                    found["circuit_name"] = self.circuits.set_index("circuitId").loc[cid, "name"]

        return {"entities": found, "clarification": clarification,
                "ambiguous_surname": next((s for s, g in by_surname.items() if len(g) > 1), None) if clarification else None}

    def merge(self, cache, new):
        """Replace only the slots the new message names, then re-resolve the race."""
        cache = dict(cache)
        if new.get("driver_id"):
            cache.pop("driver_id_2", None), cache.pop("driver_name_2", None)
        if any(new.get(k) for k in ("year", "start_year", "end_year")):  # a new period replaces the old one
            for k in ("year", "start_year", "end_year"):
                cache.pop(k, None)
        if new.get("circuit_id") and not new.get("race_name"):
            cache.pop("race_name", None)
        if new.get("race_name") and not new.get("circuit_id"):
            cache.pop("circuit_id", None), cache.pop("circuit_name", None)
        cache.update({k: v for k, v in new.items() if v is not None})

        cache.pop("race_id", None)
        year = cache.get("year")
        if year and (cache.get("race_name") or cache.get("circuit_id")):
            races = self.races[self.races["year"] == year]
            if cache.get("race_name"):
                races = races[races["name"] == cache["race_name"]]
            else:
                races = races[races["circuitId"] == cache["circuit_id"]]
            if len(races):
                row = races.iloc[0]
                cache.update(race_id=int(row["raceId"]), race_name=row["name"], circuit_id=int(row["circuitId"]),
                             circuit_name=self.circuits.set_index("circuitId").loc[row["circuitId"], "name"])
        elif cache.get("race_name") and not cache.get("circuit_id"):
            row = self.races[self.races["name"] == cache["race_name"]].sort_values("year").iloc[-1]
            cache.update(circuit_id=int(row["circuitId"]),
                         circuit_name=self.circuits.set_index("circuitId").loc[row["circuitId"], "name"])
        return cache