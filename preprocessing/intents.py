"""Rule-based and embedding intent classifiers over one label set."""
import re
import numpy as np
import pandas as pd
from preprocessing.entities import STOP_SURNAMES, norm

INTENT_EXAMPLES = {
    "driver_season_stats": ["How many points did Verstappen score in 2021?", "How many podiums did Leclerc get in 2022?",
                            "What are Alonso's career wins?", "Show Hamilton's season in 2020"],
    "driver_circuit_record": ["What is Hamilton's average finish at Silverstone?", "How many wins does Senna have at Monaco?",
                              "Vettel's best result at Suzuka", "How has Alonso done at Monza?"],
    "constructor_performance": ["How reliable was Williams between 2014 and 2021?", "How many points did Ferrari score in 2022?",
                                "How many races did McLaren win in 2007?", "Team podiums for Mercedes"],
    "head_to_head": ["Who finished ahead more often, Norris or Ricciardo at McLaren?", "Compare Hamilton and Bottas",
                     "Teammate battle between Sainz and Leclerc", "Did Perez beat Verstappen often?"],
    "race_winner": ["Who won the 2019 German Grand Prix?", "Who was on the podium at the 2021 Abu Dhabi Grand Prix?",
                    "Top 10 finishers of the 2020 Italian Grand Prix", "Which team won the 2018 Monaco Grand Prix?"],
    "circuit_facts": ["Where is Circuit de Monaco located?", "How many races were held at Spa?",
                      "Which country is Suzuka in?", "Who has the most wins at Monza?"],
    "qualifying_grid": ["Who gained the most places from the grid at Monza in 2021?", "How many pole positions did Leclerc get in 2022?",
                        "Who started on pole at the 2019 Austrian Grand Prix?", "Who lost the most positions at Baku in 2018?"],
    "pit_stops": ["What was the fastest pit stop at the 2023 Qatar Grand Prix?", "Average pit stops per driver at the 2021 French Grand Prix",
                  "How many times did Hamilton pit at the 2019 German Grand Prix?", "Slowest pit stops in a race"],
    "season_champion": ["Who led the championship points in 2023?", "Top 5 drivers in the 2018 standings",
                        "Which driver had the most wins in 2013?", "Which team scored the most points in 2016?"],
    "season_team_changes": ["Which drivers changed teams between 2020 and 2021?", "Who switched constructors for 2023?",
                            "Which drivers raced in 2012?", "Who drove for Ferrari in 2019?"],
    "podium_prediction": ["Predict Norris at the 2024 Miami Grand Prix", "Will Verstappen finish on the podium at the 2024 British Grand Prix?",
                          "Podium chance for Leclerc starting P2", "Can Piastri make the top three?"],
    "out_of_scope": ["What's the weather today?", "Give me a pasta recipe", "How much is Hamilton's salary?",
                     "Who will win the next election?", "What engine oil should my car use?"],
}

# Order matters: the most specific patterns come first.
RULES = [
    (r"weather|recipe|cook|movie|football|election|salary|net worth|girlfriend|married|tyre pressure|\bwhy\b|stock price|\bjoke\b|next season|next year|who will win", "out_of_scope"),
    (r"\bpredict|prediction|\bchances?\b|\bodds\b|\blikel|\b(reach|make|reaching) the (podium|top (three|3))|\bwill\b.*\b(podium|top three|top 3)|\bcan\b.*\b(podium|top three|top 3)", "podium_prediction"),
    (r"pit ?stops?|\bpitted\b|\bpit\b|\bstops?\b", "pit_stops"),
    (r"head.to.head|ahead(?! of (the )?(19|20)\d\d)|quicker|shared a (car|seat|team)|\bversus\b|\bvs\b|compare|teammate|\bbeat\b|out.?perform|(placed|finish\w*) (higher|better|above|in front)", "head_to_head"),
    (r"changed? teams?|switch|transfer|moved? teams?|drove for|\bleft\b|\bjoined\b|drivers?( who| that)? (raced|competed|drove|per season)|line.?up", "season_team_changes"),
    (r"championship|champion|standings|points leader|led the|top \d+ drivers|most (points|wins|victor\w+) (in|during|of) (19|20)\d\d|top of the|constructors.? (table|title)|team scored the most|had the most (wins|points)", "season_champion"),
    (r"\bpoles?\b|from the grid|gain|climb\w*|made up|(lost|lose|dropped|drop)\w*.*(places|positions)|started (first|on)|qualif|\bq3\b", "qualifying_grid"),
    (r"where is|located|location|which country|what country|how many (races|grands prix).*(held|hosted)|most (wins|victor\w+) at|first race at", "circuit_facts"),
    (r"who won|who took (the )?(win|victory)|winner|podium (at|of)|on the podium|finishers|crossed the line|which team won|race result|top (three|five|ten|\d+) (at|of|in) the|(grand prix|gp).*top (three|five|ten|\d+)", "race_winner"),
    (r"reliab|dependab|constructor|\bteam\b|did (ferrari|mclaren|williams|mercedes|red ?bull|renault|haas|alpine|aston martin)|(points|wins?|podiums?|races) .*\b(by|for) (ferrari|mclaren|williams|mercedes|red ?bull|renault)", "constructor_performance"),
    (r"(average|best|record|wins?|won|victor\w+|podiums?|results?|done|perform\w*) .*\bat\b|\bat\b.*(average|record|podiums?|wins?|victor\w+)", "driver_circuit_record"),
    (r"points|\bwins?\b|victor\w+|\bwon\b|podiums?|career|season|average finish|\bfinish\w*|\bdnf|retire", "driver_season_stats"),
]
FOLLOW_UP = re.compile(r"^\s*(and\b|what about|how about|same for|also\b|in (19|20)\d\d|(19|20)\d\d\??$)|\b(he|his|him|they|their|there)\b")


def name_masker(data_dir="data"):
    """Swap names for generic words, so the embedding compares the question, not who it is about."""
    drivers = pd.read_csv(f"{data_dir}/drivers.csv")
    words = {norm(n): "the team" for n in pd.read_csv(f"{data_dir}/constructors.csv")["name"]}
    for r in drivers.itertuples():
        for name in (f"{r.forename} {r.surname}", r.surname):
            if len(norm(name)) >= 3 and norm(name) not in STOP_SURNAMES:
                words[norm(name)] = "the driver"
    names = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    pattern = re.compile(rf"(?<!\w)(?:{names})(?!\w)")
    return lambda text: pattern.sub(lambda m: words[m.group()], norm(text))


class IntentClassifier:
    def __init__(self, model_name="all-MiniLM-L6-v2", min_score=0.45, margin=0.04):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.min_score, self.margin = min_score, margin
        self.mask = name_masker()
        self.embeddings = {i: self.model.encode([self.mask(x) for x in p], normalize_embeddings=True)
                           for i, p in INTENT_EXAMPLES.items()}

    def predict_embedding(self, text, cached_intent=None):
        rule = match_rule(text)
        if cached_intent and is_follow_up(text, rule):
            return {"intent": cached_intent, "clarify": None}
        q = self.model.encode([self.mask(text)], normalize_embeddings=True)[0]
        ranked = sorted(((float(np.max(e @ q)), i) for i, e in self.embeddings.items()), reverse=True)
        (best, intent), (second, _) = ranked[0], ranked[1]
        unsure = best < self.min_score or best - second < self.margin
        # Similarity alone never refuses: out_of_scope needs the keyword rules to agree.
        if rule == "out_of_scope":
            return {"intent": "out_of_scope", "clarify": None}
        if unsure or intent == "out_of_scope":
            return {"intent": None, "clarify": "I'm not sure what you're asking. Could you rephrase it as a Formula 1 question?"}
        return {"intent": intent, "clarify": None}


def match_rule(text):
    t = text.lower()
    return next((intent for pattern, intent in RULES if re.search(pattern, t)), None)


def is_follow_up(text, rule):
    """A follow-up does not name a new intent, so the cached one is kept."""
    t = text.lower().strip()
    short = len(t.split()) <= 4 and not re.match(r"(who|what|where|which|how|predict|compare|why)\b", t)
    if re.match(r"(and|what about|how about|same for)\b", t) or short:
        return rule in (None, "driver_season_stats")
    if rule is None and re.search(r"\b(second|third|fourth|fifth|2nd|3rd|4th|5th|runner[- ]?up)\b", t):
        return True  # asks about another finishing position of the cached race
    return rule is None and bool(FOLLOW_UP.search(t))


def reuses_cache(text):
    """True for follow-ups; a complete new question starts from its own entities."""
    t = text.lower().strip()
    short = len(t.split()) <= 4 and not re.match(r"(who|what|where|which|how|predict|compare|why)\b", t)
    return short or bool(FOLLOW_UP.search(t))


def predict_rule_based(text, cached_intent=None):
    rule = match_rule(text)
    if cached_intent and is_follow_up(text, rule):
        return cached_intent
    return rule or "out_of_scope"