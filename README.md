# F1 Graph-RAG Assistant

## Run
1. `pip install -r requirements.txt` (scikit-learn must stay 1.6.1: the model was saved with it)
2. `config.txt` (not committed): `URI=`, `USERNAME=`, `PASSWORD=` on separate lines
3. `.env` (not committed): `GROQ_API_KEY=...`
4. `python check_schema.py` and compare with the names used in `retrieval/templates.py`
5. `streamlit run app.py`

## Intent classification
Deployed: rule-based (`predict_rule_based` in `preprocessing/intents.py`). The embedding classifier is implemented and
evaluated on the same labelled set. See the intent comparison in the report (section 3) for accuracy, confusion matrices
and the reason for this choice.

## Evaluation
    python evaluation/make_test_sets.py
    python -m evaluation.run_eval all
Rating rubric (fluency): 1 unreadable, 2 hard to follow, 3 understandable but stiff, 4 clear, 5 natural and precise.
The automatic correctness and faithfulness scores are heuristics; spot-check them.

## Schema
The application only reads the Milestone 2 graph. It adds, renames and removes nothing.

## Pre-race features
The app computes the features itself, in `prediction/features.py`, from the Milestone 1 CSVs in `data/` (results, races,
circuits, qualifying, drivers, constructors). It repeats the Milestone 1 notebook: results are deduplicated to one row per
driver and race, joined to the race, circuit, qualifying position, driver nationality and constructor, then:
- `log_grid` = ln(grid), with a pit-lane start (grid 0) counted as the back of the field; `quali_eff` = qualifying position
  (the grid when there is no qualifying record); `grid_penalty` = grid - quali_eff.
- `is_home` = 1 when the driver's nationality maps to the circuit's country (explicit dictionary, as in Milestone 1).
- `circuit_fr_rate` = the circuit's podium rate for front-row starts in earlier races, smoothed toward the all-circuit rate
  (prior weight 10, default 0.7).
- `team_form` = the team's podiums over its last 6 races, smoothed toward 3 / field size (weight 10); renamed teams share one history.
- `driver_form` = the driver's podiums over his last 5 races, smoothed toward 3 / field size (weight 3).
Leakage rule (same as Milestone 1): every history feature uses only races before the scored race; the scored race's own
result never enters its row. We checked that this code reproduces the Milestone 1 feature table for all 26,668 rows.
The saved model and threshold are loaded from `artifacts/podium_model.joblib`; nothing is retrained.
SHAP is computed live with the Milestone 1 setup: the P(podium) function against 100 training rows sampled with seed 42
(the exact Shapley computation, so it is deterministic).
Facts shown beside the explanation (the driver's record at the circuit, the team's reliability) come from Cypher templates
and use only races dated strictly before the scored race.

## Refused questions
Topics outside Formula 1, and F1 questions the graph cannot answer (salaries, personal life, causes such as
"why did he crash", future events other than a podium prediction).

## Report
`F1_Milestone3_Report` (PDF) holds the architecture diagram, question types, intent and LLM comparisons, qualitative sheet,
error analysis, improvements and remaining limitations.
