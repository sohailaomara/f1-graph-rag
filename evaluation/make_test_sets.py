"""Writes the labelled test sets. Phrasings differ from the classifier examples."""
import json
from pathlib import Path

OUT = Path(__file__).parent / "data"

QUESTIONS = {
 "driver_season_stats": ["What was Charles Leclerc's points tally in 2023?", "Give me Sebastian Vettel's career win count",
                         "How often did Valtteri Bottas finish on a podium during 2019?", "What was Lando Norris's average finish in 2022?", "Total points for Carlos Sainz in 2021"],
 "driver_circuit_record": ["What is Max Verstappen's average finishing position at Monza?", "How many victories has Lewis Hamilton taken at Silverstone?",
                           "Fernando Alonso's podium record at Barcelona", "What is the best Daniel Ricciardo has managed at Monaco?", "How well has Sergio Perez done at Baku?"],
 "constructor_performance": ["How dependable were McLaren from 2015 to 2018?", "What points total did Mercedes reach in 2019?",
                             "How many victories did Red Bull collect in 2013?", "Give me the Renault team's reliability in 2020", "How many podiums did Ferrari take between 2000 and 2004?"],
 "head_to_head": ["Between George Russell and Lewis Hamilton, who placed higher more times?", "Leclerc vs Sainz at Ferrari",
                  "Did Alonso outperform Stroll in 2023?", "How did Button and Lewis Hamilton stack up as teammates?", "Compare Gasly with Ocon in 2023"],
 "race_winner": ["Who took victory at the 2022 Hungarian Grand Prix?", "Name the top three finishers of the 2017 Brazilian Grand Prix",
                 "Which team won the 2020 British Grand Prix?", "Show the top ten finishers of the 2021 Dutch Grand Prix", "Winner of the 2016 Spanish GP"],
 "circuit_facts": ["In which country is the Hungaroring?", "How many Grands Prix has Silverstone hosted?",
                   "Whereabouts is Interlagos located?", "Who has won the most at Spa, I mean most wins at Spa?", "What country is the Suzuka track in?"],
 "qualifying_grid": ["Which driver made up the most places from the grid at Silverstone in 2021?", "Who was on pole for the 2022 French Grand Prix?",
                     "Count of pole positions for Lewis Hamilton in 2016", "Who dropped the most positions at Monza in 2019?", "Biggest gain from grid to flag at Interlagos in 2022"],
 "pit_stops": ["Quickest pit stop of the 2021 Italian Grand Prix?", "What was the mean number of pit stops per driver at the 2022 Spanish Grand Prix?",
               "Show Max Verstappen's pit stops in the 2021 French Grand Prix", "Which was the longest pit stop at the 2019 British Grand Prix?", "Fastest stop at the 2018 Chinese Grand Prix pit lane"],
 "season_champion": ["Who topped the championship in 2012?", "Give the top 5 drivers of the 2015 standings",
                     "Which driver had the most wins in 2004?", "Which constructor was champion on points in 2008?", "Who was points leader for 2010?"],
 "season_team_changes": ["Which drivers switched teams from 2022 to 2023?", "Who moved teams between 2018 and 2019?",
                         "List the drivers who competed in 2005", "Who drove for McLaren in 2010?", "Which drivers transferred for the 2021 season?"],
 "podium_prediction": ["Predict Lewis Hamilton at the 2023 British Grand Prix", "What are the chances of Alonso reaching the podium at the 2023 Monaco Grand Prix?",
                       "Will Sainz make the podium at the 2024 Italian Grand Prix?", "Forecast: Russell starting P3 at the 2024 Austrian Grand Prix, predict podium", "Can Norris finish top three at the 2024 Dutch Grand Prix?"],
 "out_of_scope": ["Is it going to rain in Cairo tomorrow?", "How do I cook koshari?", "What is Lewis Hamilton's net worth?",
                  "Who is Charles Leclerc's girlfriend?", "Which football club won the league?"],
}

def case(*turns, intent, kind="normal"):
    return {"turns": list(turns), "intent": intent, "kind": kind}

# One QA item per intent family, plus follow-ups, ambiguity, out-of-scope and empty results.
QA = [case(q, intent=i, kind="out_of_scope" if i == "out_of_scope" else "normal")
      for i, qs in QUESTIONS.items() if i != "podium_prediction" for q in qs[:2]]
QA += [
    case("How many points did Lewis Hamilton score in 2019?", "And in 2020?", intent="driver_season_stats", kind="follow_up"),
    case("How many points did Lewis Hamilton score in 2019?", "What about Norris?", intent="driver_season_stats", kind="follow_up"),
    case("Max Verstappen's wins at Silverstone", "What about Monza?", intent="driver_circuit_record", kind="follow_up"),
    case("Who won the 2019 German Grand Prix?", "And in 2018?", intent="race_winner", kind="follow_up"),
    case("How many wins did Schumacher have in 2004?", intent="driver_season_stats", kind="ambiguous"),
    case("What is Hill's average finish at Monza?", intent="driver_circuit_record", kind="ambiguous"),
    case("How many points did Lewis Hamilton score in 1960?", intent="driver_season_stats", kind="empty"),
    case("Who won the 1950 Qatar Grand Prix?", intent="race_winner", kind="empty"),
    case("How many points did Ferrari score in 1930?", intent="constructor_performance", kind="empty"),
]

PREDICTIONS = [  # driverId, year, Grand Prix
    [830, 2024, "Bahrain Grand Prix"], [846, 2024, "Miami Grand Prix"], [1, 2024, "British Grand Prix"],
    [4, 2024, "Monaco Grand Prix"], [840, 2024, "Italian Grand Prix"], [807, 2024, "Dutch Grand Prix"],
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    intent_set = [{"question": q, "intent": i} for i, qs in QUESTIONS.items() for q in qs]
    qualitative = [{"turns": [q], "intent": i} for i, qs in QUESTIONS.items()
                   if i not in ("out_of_scope", "podium_prediction") for q in qs[:4]]
    for name, data in (("intent_test", intent_set), ("qa_test", QA), ("qualitative_40", qualitative),
                       ("prediction_cases", PREDICTIONS)):
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(name, len(data))
