"""Parameterised Cypher templates. User text is only ever passed as a query parameter."""
import os
import re
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

def read_config(path="config.txt"):
    with open(path, encoding="utf-8") as f:
        return dict((p.strip() for p in line.split("=", 1)) for line in f if "=" in line)

NAME = "d.forename + ' ' + d.surname"
BASE = "MATCH (res:Result)-[:FOR_RACE]->(r:Race), (res)-[:BY_DRIVER]->(d:Driver)"
YEARS = ("($year IS NULL OR r.year = $year) AND ($start_year IS NULL OR r.year >= $start_year) "
         "AND ($end_year IS NULL OR r.year <= $end_year)")
STATS = ("count(res) AS Entries, sum(res.points) AS Points, "
         "sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS Wins, "
         "sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS Podiums, "
         "round(avg(res.positionOrder), 2) AS Avg_Finish, min(res.positionOrder) AS Best_Finish")
PERIOD = "min(r.year) AS From_Season, max(r.year) AS To_Season"

def T(required, cypher, graphical=False):
    return {"required": required, "cypher": cypher.strip(), "graphical": graphical}

def race_rows(where, order, limit):
    return f"""{BASE}, (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.raceId = $race_id {where}
RETURN r.name AS Race, r.year AS Year, {NAME} AS Driver, c.constructor_name AS Constructor,
       res.grid AS Grid, res.positionOrder AS Position
ORDER BY {order} LIMIT {limit}"""

def pits(ret):
    return f"""MATCH (p:PitStop)-[:FOR_RACE]->(r:Race {{raceId: $race_id}}), (p)-[:BY_DRIVER]->(d:Driver)
{ret}"""

def gains(order):
    return f"""{BASE}, (r)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
WHERE r.year = $year AND res.grid > 0
RETURN r.name AS Race, r.year AS Year, c.circuit_name AS Circuit, {NAME} AS Driver,
       res.grid AS Grid, res.positionOrder AS Finish, res.grid - res.positionOrder AS Places_Gained
ORDER BY Places_Gained {order} LIMIT 5"""

AT_CIRCUIT = "MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id})"

TEMPLATES = {
    "driver_season_stats": T(["driver_id"], f"""{BASE}
WHERE d.driverId = $driver_id AND {YEARS}
WITH d, {STATS}, {PERIOD}
RETURN {NAME} AS Driver, From_Season, To_Season, Entries, Points, Wins, Podiums, Avg_Finish, Best_Finish"""),
    "driver_circuit_record": T(["driver_id", "circuit_id"], f"""{BASE}, (r)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
WHERE d.driverId = $driver_id AND {YEARS}
WITH d, c, {STATS}, {PERIOD}
RETURN {NAME} AS Driver, c.circuit_name AS Circuit, From_Season, To_Season, Entries, Wins, Podiums, Avg_Finish, Best_Finish"""),
    "constructor_performance": T(["constructor_id"], f"""MATCH (res:Result)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor {{constructorId: $constructor_id}}), (res)-[:HAS_STATUS]->(st:Status)
WHERE {YEARS}
WITH c, {STATS}, {PERIOD},
     sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS Classified
RETURN c.constructor_name AS Constructor, From_Season, To_Season, Entries, Points, Wins, Podiums,
       Classified, round(toFloat(Classified) / Entries, 4) AS Reliability"""),
    "head_to_head": T(["driver_id", "driver_id_2"], f"""MATCH (a:Result)-[:FOR_RACE]->(r:Race), (a)-[:BY_DRIVER]->(d1:Driver {{driverId: $driver_id}}),
      (a)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (b:Result)-[:FOR_RACE]->(r), (b)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver_id_2}}), (b)-[:FOR_CONSTRUCTOR]->(c)
WHERE ($constructor_id IS NULL OR c.constructorId = $constructor_id) AND {YEARS}
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       c.constructor_name AS Constructor, count(r) AS Shared_Races,
       sum(CASE WHEN a.positionOrder < b.positionOrder THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN b.positionOrder < a.positionOrder THEN 1 ELSE 0 END) AS Driver_2_Ahead,
       sum(a.points) AS Driver_1_Points, sum(b.points) AS Driver_2_Points"""),
    "head_to_head_any": T(["driver_id", "driver_id_2"], f"""MATCH (a:Result)-[:FOR_RACE]->(r:Race), (a)-[:BY_DRIVER]->(d1:Driver {{driverId: $driver_id}})
MATCH (b:Result)-[:FOR_RACE]->(r), (b)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver_id_2}})
WHERE {YEARS}
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       count(r) AS Shared_Races,
       sum(CASE WHEN a.positionOrder < b.positionOrder THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN b.positionOrder < a.positionOrder THEN 1 ELSE 0 END) AS Driver_2_Ahead,
       sum(a.points) AS Driver_1_Points, sum(b.points) AS Driver_2_Points"""),
    "race_podium": T(["race_id"], race_rows("AND res.positionOrder <= 3", "Position", 3), True),
    "race_top10": T(["race_id"], race_rows("", "Position", 10), True),
    "circuit_facts": T(["circuit_id"], f"""MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
WHERE {YEARS}
RETURN c.circuit_name AS Circuit, c.circuit_loc AS Location, c.circuit_country AS Country,
       count(r) AS Total_Races, min(r.year) AS First_Season, max(r.year) AS Last_Season"""),
    "circuit_most_wins": T(["circuit_id"], f"""{AT_CIRCUIT}, (res)-[:BY_DRIVER]->(d:Driver)
WHERE res.positionOrder = 1 AND {YEARS}
RETURN {NAME} AS Driver, c.circuit_name AS Circuit, count(res) AS Wins ORDER BY Wins DESC, Driver LIMIT 5""", True),
    "grid_gains": T(["circuit_id", "year"], gains("DESC"), True),
    "grid_losses": T(["circuit_id", "year"], gains("ASC"), True),
    "pole_sitter": T(["race_id"], race_rows("AND res.grid = 1", "Position", 1), True),
    "driver_poles": T(["driver_id"], f"""{BASE}
WHERE d.driverId = $driver_id AND res.grid = 1 AND {YEARS}
WITH d, count(res) AS Starts_From_Grid_1, {PERIOD}
RETURN {NAME} AS Driver, Starts_From_Grid_1, From_Season, To_Season"""),
    "pit_fastest": T(["race_id"], pits(f"""RETURN r.name AS Race, r.year AS Year, {NAME} AS Driver, p.lap AS Lap, p.duration AS Duration_Sec
ORDER BY p.milliseconds ASC LIMIT 5"""), True),
    "pit_slowest": T(["race_id"], pits(f"""RETURN r.name AS Race, r.year AS Year, {NAME} AS Driver, p.lap AS Lap, p.duration AS Duration_Sec
ORDER BY p.milliseconds DESC LIMIT 5"""), True),
    "pit_average": T(["race_id"], pits("""WITH d, count(p) AS stops
RETURN round(avg(stops), 2) AS Avg_Stops_Per_Driver, count(d) AS Drivers_Who_Stopped, sum(stops) AS Total_Stops""")),
    "pit_driver": T(["race_id", "driver_id"], pits(f"""WHERE d.driverId = $driver_id
RETURN r.name AS Race, r.year AS Year, {NAME} AS Driver, p.lap AS Lap, p.duration AS Duration_Sec ORDER BY Lap LIMIT 10"""), True),
    "season_drivers_points": T(["year"], f"""{BASE}
WHERE r.year = $year
WITH d, sum(res.points) AS Points, sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS Wins
RETURN {NAME} AS Driver, $year AS Season, Points, Wins ORDER BY Points DESC, Wins DESC LIMIT 5"""),
    "season_most_wins": T(["year"], f"""{BASE}
WHERE r.year = $year AND res.positionOrder = 1
RETURN {NAME} AS Driver, $year AS Season, count(res) AS Wins ORDER BY Wins DESC LIMIT 5"""),
    "season_teams_points": T(["year"], """MATCH (res:Result)-[:FOR_RACE]->(r:Race {year: $year}), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN c.constructor_name AS Constructor, $year AS Season, sum(res.points) AS Points ORDER BY Points DESC LIMIT 5"""),
    "team_changes": T(["start_year", "end_year"], f"""{BASE}, (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.year IN [$start_year, $end_year]
WITH d, r.year AS season, c.constructor_name AS team, count(res) AS entries
ORDER BY season, entries DESC, team
WITH d, season, collect(team)[0] AS team
WITH d, max(CASE WHEN season = $start_year THEN team END) AS From_Team,
        max(CASE WHEN season = $end_year THEN team END) AS To_Team
WHERE From_Team <> To_Team
RETURN {NAME} AS Driver, From_Team, To_Team ORDER BY Driver LIMIT 30"""),
    "season_lineup": T(["year"], f"""{BASE}, (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.year = $year AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
WITH DISTINCT d, c
RETURN count(DISTINCT d) AS Driver_Count, collect({NAME} + ' (' + c.constructor_name + ')')[..60] AS Drivers"""),
}

def choose_template(intent, question, e):
    """Pick the query for this intent from the wording and the entities available."""
    q = question.lower()
    has = lambda p: re.search(p, q)
    if intent == "race_winner":
        return "race_top10" if has(r"top (10|ten|5|five)|finishers|full result|points scorers") else "race_podium"
    if intent == "circuit_facts":
        return "circuit_most_wins" if has(r"most (wins|victor\w+)|won the most|most successful") else "circuit_facts"
    if intent == "qualifying_grid":
        if has(r"\bpoles?\b|started (first|on)"):
            return "pole_sitter" if has(r"\bwho\b") and e.get("race_id") else "driver_poles"
        return "grid_losses" if has(r"\blost\b|\blose|dropped") else "grid_gains"
    if intent == "pit_stops":
        if has(r"average|\bavg\b|per driver"):
            return "pit_average"
        if has(r"slowest|longest"):
            return "pit_slowest"
        return "pit_driver" if e.get("driver_id") and not has(r"fastest|quickest") else "pit_fastest"
    if intent == "season_champion":
        if has(r"team|constructor"):
            return "season_teams_points"
        return "season_most_wins" if has(r"most (race )?wins|won the most") else "season_drivers_points"
    if intent == "season_team_changes":
        return "team_changes" if has(r"chang|switch|transfer|moved|\bleft\b") else "season_lineup"
    return intent

PARAMS = ["driver_id", "driver_id_2", "constructor_id", "circuit_id", "race_id", "year", "start_year", "end_year"]
LABELS = {"driver_id": "a driver", "driver_id_2": "a second driver", "constructor_id": "a team", "circuit_id": "a circuit",
          "race_id": "a Grand Prix and year", "year": "a season", "start_year": "the first season", "end_year": "the second season"}

class GraphRetriever:
    def __init__(self, config_path="config.txt"):
        from neo4j import GraphDatabase
        cfg = read_config(config_path)
        self.driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))

    def close(self):
        self.driver.close()

    def run(self, cypher, params):
        with self.driver.session() as session:
            return [r.data() for r in session.run(cypher, parameters=params)]

    def execute(self, intent, entities, question=""):
        name = choose_template(intent, question, entities)
        spec = TEMPLATES[name]
        params = {k: entities.get(k) for k in PARAMS}
        if name == "team_changes" and params["year"] and not params["start_year"]:
            params["start_year"], params["end_year"] = params["year"] - 1, params["year"]
        missing = [LABELS[k] for k in spec["required"] if params[k] is None]
        used = {k: v for k, v in params.items() if f"${k}" in spec["cypher"]}
        records = [] if missing else self.run(spec["cypher"], used)
        # An aggregation over no matches can return a row of zeros: treat it as empty.
        records = [r for r in records if not any(r.get(k) == 0 for k in ("Entries", "Total_Races", "Shared_Races", "Total_Stops", "Driver_Count"))]
        if name == "head_to_head" and not records and not missing and params["constructor_id"] is None:
            # Never teammates: compare the two drivers over every race they both entered.
            name, spec = "head_to_head_any", TEMPLATES["head_to_head_any"]
            used = {k: v for k, v in params.items() if f"${k}" in spec["cypher"]}
            records = [r for r in self.run(spec["cypher"], used) if r.get("Shared_Races")]
        return {"missing": missing, "template": name, "cypher": spec["cypher"], "params": used,
                "records": records, "graphical": spec["graphical"]}

    def get_pre_race_facts(self, driver_id, constructor_id, circuit_id, target_date):
        """Facts from races strictly before the scored race."""
        at_circuit = f"""{BASE}, (r)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
WHERE d.driverId = $driver_id AND toString(r.date) < $date
WITH d, c, count(res) AS Prior_Entries,
     sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS Prior_Podiums, round(avg(res.positionOrder), 2) AS Prior_Avg_Finish
RETURN {NAME} AS Driver, c.circuit_name AS Circuit, Prior_Entries, Prior_Podiums, Prior_Avg_Finish"""
        team = """MATCH (res:Result)-[:FOR_RACE]->(r:Race), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId: $constructor_id}),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE toString(r.date) < $date AND r.year = toInteger(left($date, 4))
WITH c, count(res) AS Season_Entries_Before_Race,
     sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS Classified
RETURN c.constructor_name AS Constructor, Season_Entries_Before_Race, Classified"""
        p = {"driver_id": driver_id, "constructor_id": constructor_id, "circuit_id": circuit_id, "date": str(target_date)}
        return self.run(at_circuit, p) + self.run(team, p)