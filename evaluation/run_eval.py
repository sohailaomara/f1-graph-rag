"""Run from the project root:  python -m evaluation.run_eval [intents|llm|predict|sheet|all]"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

from preprocessing.entities import EntityExtractor
from preprocessing.intents import IntentClassifier, predict_rule_based, reuses_cache
from llm.generator import AVAILABLE_MODELS, LLMRunner, build_grounded_prompt, build_explanation_prompt

DATA, OUT = Path("evaluation/data"), Path("evaluation/results")
load = lambda n: json.loads((DATA / f"{n}.json").read_text(encoding="utf-8"))
WORD_NUMBERS = {"once": "1", "twice": "2", "thrice": "3"}  # "won twice" states the figure 2
numbers = lambda s: {float(n) for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"\b(once|twice|thrice)\b", lambda m: WORD_NUMBERS[m.group()], str(s).lower()).replace(",", ""))}
REFUSAL_CUES = ("do not have", "don't have", "cannot", "can't", "unable to",
                "not enough", "no data", "no rows", "no records",
                "does not include", "does not contain", "which one",
                "no relevant", "outside the scope", "out of scope",
                "outside the data", "not available", "doesn't contain",
                "doesn't include", "doesn't have", "does not have")
# Which returned columns an answer must state, chosen from the wording of the question.
ASKED = [(r"points tally|points total|total points|how many points", "Points"), (r"win count|victor|\bwins\b", "Wins"),
         (r"podium", "Podiums"), (r"average finish", "Avg_Finish"), (r"mean number|average .*pit", "Avg_Stops_Per_Driver"),
         (r"best", "Best_Finish"), (r"reliab|dependab", "Reliability"), (r"country", "Country"),
         (r"located|whereabouts", "Location"), (r"how many (races|grands prix)", "Total_Races"),
         (r"ahead|higher| vs |compare|outperform|stack up", "Driver_1_Ahead"),
         (r"ahead|higher| vs |compare|outperform|stack up", "Driver_2_Ahead")]
SEVERAL = r"top (three|five|ten|3|5|10)|which drivers|who moved|switched|transferred|on the podium|list"


def plain(text):
    """Fold typographic characters so that curly quotes and narrow spaces do not count as errors."""
    return unicodedata.normalize("NFKC", str(text)).replace("\u2019", "'").replace("\u2010", "-").lower()


def intents():
    items, clf = load("intent_test"), IntentClassifier()
    truth = [i["intent"] for i in items]
    labels = sorted(set(truth))
    preds = {"rule_based": [predict_rule_based(i["question"]) for i in items],
             "embedding": [clf.predict_embedding(i["question"])["intent"] or "ask_rephrase" for i in items]}
    for name, p in preds.items():
        cols = labels + ["ask_rephrase"]
        matrix = pd.DataFrame(confusion_matrix(truth, p, labels=cols), index=cols, columns=cols).loc[labels]
        matrix.to_csv(OUT / f"confusion_{name}.csv")
        print(f"{name}: accuracy {accuracy_score(truth, p):.3f} on {len(items)} questions")
    pd.DataFrame({"question": [i["question"] for i in items], "truth": truth, **preds}).to_csv(OUT / "intent_predictions.csv", index=False)

def fresh():
    """Held-out intent sets written after the rules were frozen (intent_fresh, then intent_holdout2)."""
    clf = IntentClassifier()
    for name in ("intent_fresh", "intent_holdout2"):
        items = load(name)
        truth = [i["intent"] for i in items]
        preds = {"rule_based": [predict_rule_based(i["question"]) for i in items],
                 "embedding": [clf.predict_embedding(i["question"])["intent"] or "ask_rephrase" for i in items]}
        for model, p in preds.items():
            print(f"{name} {model}: accuracy {accuracy_score(truth, p):.3f} on {len(items)} questions")
        pd.DataFrame({"question": [i["question"] for i in items], "truth": truth, **preds}).to_csv(OUT / f"{name}_predictions.csv", index=False)


def coverage():
    """Year-filtered circuit facts and head-to-head between non-teammates (needs Neo4j)."""
    rows = []
    for c in build_cases([{"turns": [x["question"]], "intent": x["intent"]} for x in load("coverage_cases")]):
        exp = next(x["expect"] for x in load("coverage_cases") if x["question"] == c["question"])
        rec = c["records"]
        if isinstance(exp, dict):
            ok = bool(rec) and all(float(rec[0].get(k, -1)) == v for k, v in exp.items())
        else:
            ok = bool(rec) if exp == "rows" else not rec
        rows.append({"question": c["question"], "expected": exp, "records": json.dumps(rec[:2], default=str), "pass": ok})
        print("PASS" if ok else "FAIL", "|", c["question"], "|", rec[:1])
    pd.DataFrame(rows).to_csv(OUT / "coverage.csv", index=False)


def build_cases(items):
    from retrieval.templates import GraphRetriever
    extractor, retriever = EntityExtractor("data"), GraphRetriever("config.txt")
    for item in items:
        cache, ext = {}, None
        for turn in item["turns"]:
            ext = extractor.extract(turn)
            cache = extractor.merge(cache if reuses_cache(turn) else {}, ext["entities"])
        question = item["turns"][-1]  # the app sends the model only the latest message
        records = []
        if item["intent"] != "out_of_scope" and not ext["clarification"]:
            records = retriever.execute(item["intent"], cache, item["turns"][-1])["records"]
        yield {**item, "history": " / ".join(item["turns"]), "question": question, "entities": cache, "records": records}
    retriever.close()

def score(case, answer):
    low, question = plain(answer), plain(case.get("history", case["question"]))
    low_numbers = re.sub(r"formula[\s-]*1\b", "formula one", low)  # the sport's name is not a figure
    stated = re.sub(r"(?m)^[\s*#>-]*\d+[.)](?=[\s*])", " ", low_numbers)  # list numbering is not a claimed figure
    if not case["records"]:  # out of scope, ambiguous or empty: should not state facts
        ok = float(any(c in low for c in REFUSAL_CUES))
        return ok, float(not (numbers(stated) - numbers(question)))
    size = 3 if re.search(r"top (three|3)|podium", question) else 5
    rows = case["records"][:size] if re.search(SEVERAL, question) else case["records"][:1]
    values = []
    for row in rows:
        columns = [c for pattern, c in ASKED if c in row and re.search(pattern, question)]
        columns = columns or [c for c in ("Driver", "Constructor") if c in row][:1]
        values += [row[c] for c in columns]
    found = [bool(numbers(v) & numbers(low)) if isinstance(v, (int, float)) else plain(v) in low for v in values]
    allowed = numbers(case["records"]) | numbers(question) | numbers(case["entities"])
    allowed.add(float(len(case["records"])))
    return sum(found) / max(len(found), 1), float(not (numbers(stated) - allowed))


def summarise(df):
    summary = df.groupby(["model", "prompt"])[["correctness", "faithfulness", "refusal", "latency_sec",
                                               "input_tokens", "output_tokens"]].mean().round(3)
    summary.to_csv(OUT / "llm_summary.csv")
    print(summary.to_string())

def rescore():
    """Score the saved answers again, without calling any model."""
    df = pd.read_csv(OUT / "llm_runs.csv")
    extractor = EntityExtractor("data")
    for i, r in df.iterrows():
        cache = {}
        for turn in r["question"].split(" / "):  # rebuild the entities the model was given
            cache = extractor.merge(cache if reuses_cache(turn) else {}, extractor.extract(turn)["entities"])
        case = {"question": r["question"], "history": r["question"], "records": json.loads(r["records"]), "entities": cache}
        correct, faithful = score(case, str(r["answer"]))
        df.loc[i, ["correctness", "faithfulness"]] = correct, faithful
        if r["kind"] == "out_of_scope":
            df.loc[i, "refusal"] = correct
    df.to_csv(OUT / "llm_runs.csv", index=False)
    summarise(df)

def llm():
    runner, rows = LLMRunner(), []
    cases = list(build_cases(load("qa_test")))
    for model in AVAILABLE_MODELS:
        for style in (False, True):
            for c in cases:
                # Every model sees the same prompt, including empty rows, to measure refusal.
                prompt = build_grounded_prompt(c["question"], c["intent"], c["entities"], c["records"], style)
                a = runner.generate(prompt, model, c["records"])
                if a["error"]:
                    print("call failed, skipped:", model, c["question"])
                    continue
                correct, faithful = score(c, a["answer"])
                rows.append({"model": model, "prompt": "few_shot" if style else "zero_shot", "kind": c["kind"],
                             "question": c["history"], "records": json.dumps(c["records"], default=str), "correctness": correct, "faithfulness": faithful,
                             "refusal": correct if c["kind"] == "out_of_scope" else None, "answer": a["answer"],
                             "latency_sec": a["latency_sec"], "input_tokens": a["input_tokens"], "output_tokens": a["output_tokens"]})
    if not rows:
        sys.exit("No successful model calls. Check GROQ_API_KEY.")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "llm_runs.csv", index=False)
    summarise(df)

def numbers_ok(answer, contribs, prob):
    """Share of quoted percentages that match a given effect_percentage_points value or the probability."""
    allowed = [abs(c["effect_percentage_points"]) for c in contribs] + [prob * 100]
    quoted = [float(x) for x in re.findall(r"(?<![\w.])[-+\u2212]?\s?(\d+(?:\.\d+)?)\s?(?:%|percentage points?|points?)", answer)]
    if not quoted:
        return 1.0
    return sum(any(abs(q - a) <= 0.15 for a in allowed) for q in quoted) / len(quoted)

def predict():
    from prediction.explainer import PodiumPredictor
    from retrieval.templates import GraphRetriever
    predictor, retriever, runner = PodiumPredictor(), GraphRetriever("config.txt"), LLMRunner()
    races, rows = predictor.store.races, []
    for driver_id, year, name in load("prediction_cases"):
        race_id = int(races[(races.year == year) & (races.name == name)].raceId.iloc[0])
        values, info = predictor.store.compute(driver_id, race_id)
        out = predictor.predict_and_explain(values)
        facts = retriever.get_pre_race_facts(driver_id, info["constructor_id"], info["circuit_id"], info["date"])
        prompt = build_explanation_prompt(out["readable_features"], out["probability"], out["predicted_class"],
                                          out["contributions"], predictor.global_shap, facts)
        for model in AVAILABLE_MODELS:
            a = runner.generate(prompt, model, out["contributions"])
            if a["error"]:
                continue
            top = [c["feature"] for c in out["contributions"][:3]]
            rows.append({"model": model, "driver_id": driver_id, "race": f"{year} {name}", "probability": out["probability"],
                         "class": out["predicted_class"], "actual_finish": info["actual_finish"],
                         "fidelity": sum(f.lower() in a["answer"].lower() for f in top) / 3,
                         "numbers_match": round(numbers_ok(a["answer"], out["contributions"], out["probability"]), 3),
                         "causal_flag": bool(re.search(r"\b(caus\w+|because of|led to|resulted in)\b", a["answer"], re.I)),
                         "explanation": a["answer"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "explanations.csv", index=False)
    print(df.drop(columns="explanation").to_string(index=False))
    if len(df) and df["class"].nunique() < 2:
        print("WARNING: add cases so that both Podium and Not Podium are predicted.")

def sheet():
    runner, rows = LLMRunner(), []
    for n, c in enumerate(build_cases(load("qualitative_40")), 1):
        prompt = build_grounded_prompt(c["question"], c["intent"], c["entities"], c["records"], True)
        for model in AVAILABLE_MODELS:
            a = runner.generate(prompt, model, c["records"])
            rows.append({"item": n, "intent": c["intent"], "question": c["question"], "model": model, "answer": a["answer"],
                         "rater1_fluency_1_5": "", "rater2_fluency_1_5": "", "causal_language_yn": ""})
    pd.DataFrame(rows).to_csv(OUT / "qualitative_sheet.csv", index=False)
    for r in rows:
        print(f"\n[{r['item']}] {r['model']} | {r['question']}\n{r['answer']}")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stages = {"intents": intents, "fresh": fresh, "llm": llm, "predict": predict, "sheet": sheet, "coverage": coverage}
    if sys.argv[1:] == ["rescore"]:
        OUT.mkdir(exist_ok=True)
        sys.exit(rescore())
    chosen = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in stages.items():
        if chosen in (name, "all"):
            print(f"\n=== {name} ===")
            fn()