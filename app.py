import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st

from preprocessing.intents import is_follow_up, match_rule, reuses_cache, predict_rule_based
from preprocessing.entities import EntityExtractor
from retrieval.templates import GraphRetriever
from llm.generator import LLMRunner, AVAILABLE_MODELS, build_grounded_prompt, build_explanation_prompt
from prediction.explainer import PodiumPredictor
from prediction import features

st.set_page_config(page_title="F1 Graph-RAG & Podium Assistant", layout="wide")
REFUSAL = "I do not have the knowledge to answer that question."

@st.cache_resource
def load_services():
    return (EntityExtractor("data"), GraphRetriever("config.txt"), LLMRunner(),
            PodiumPredictor("artifacts/podium_model.joblib", "data"))

@st.cache_data
def feature_medians():
    table = predictor.store.table.query("split != 'warmup'")
    cols = [n for n in features.INPUTS if n in table.columns]
    return {k: float(v) for k, v in table[cols].median().items()}

def default_value(name, candidate=None):
    """A default for one feature, always inside its accepted range."""
    _, low, high, step, _ = features.INPUTS[name]
    v = candidate
    if v is None or v != v:                      # missing or NaN: use the median
        v = feature_medians().get(name)
    if v is None or v != v:                      # no median either: middle of the range
        v = (low + high) / 2
    if isinstance(step, int):
        v = round(v)
    return float(min(max(v, low), high))

extractor, retriever, llm, predictor = load_services()
state = st.session_state
for key, default in {"messages": [], "intent": None, "cache": {}, "pending": None, "view": "Chat",
                     "info": None, "defaulted": set()}.items():
    state.setdefault(key, default)
# A widget's value can only be changed before it is drawn, so view switches are applied here.
if state.get("next_view"):
    state.view = state.pop("next_view")

with st.sidebar:
    state.view = state.view or "Chat"
    st.radio("View", ["Chat", "Podium prediction"], key="view")
    model_a = st.selectbox("Model A", AVAILABLE_MODELS, index=0)
    model_b = st.selectbox("Model B", AVAILABLE_MODELS, index=1)
    few_shot = st.checkbox("Few-shot prompting", value=True)
    st.divider()
    st.subheader("Entity cache")
    cache_box = st.empty()
    cache_box.json(state.cache)
    if st.button("Reset conversation"):
        state.update(messages=[], intent=None, cache={}, pending=None)
        st.rerun()

turn = {}  # what is known about the message being handled, for the log

def say(text, **extra):
    state.messages.append({"role": "assistant", "text": text, **extra})
    if "answers" not in extra:  # turns with model answers are logged once per model
        llm.log_turn({"intent": None, "entities": dict(state.cache), "template": None, "cypher": None, "params": None,
                      "records": [], "prompt": None, "answer": text, "model": None, "latency_sec": None,
                      "input_tokens": None, "output_tokens": None, **turn})

def prefill():
    """Fill the prediction form from the cache, marking values the user did not supply."""
    c = state.cache
    values, info = {}, None
    if c.get("driver_id") and c.get("race_id"):
        values, info = predictor.store.compute(c["driver_id"], c["race_id"])
    supplied = {}
    if c.get("grid"):
        supplied["grid"] = c["grid"]
    if c.get("quali"):
        supplied["quali_eff"] = c["quali"]
    for name in features.INPUTS:
        # User-supplied values are kept as typed, so out-of-range ones are still refused with a message.
        # Everything else is a default, clamped into the accepted range.
        state[f"in_{name}"] = float(supplied[name]) if name in supplied else default_value(name, values.get(name))
    state.defaulted = set(features.INPUTS) - set(supplied)
    state.info = info

def handle(question):
    state.messages.append({"role": "user", "text": question})
    turn.clear()
    turn["user_message"] = question
    pending, state.pending = state.pending, None
    follow_up = reuses_cache(question)
    ext = extractor.extract(question, pending_surname=pending and pending.get("surname"))
    rule = match_rule(question)

    if pending and (rule is None or is_follow_up(question, rule)):  # reply to a clarification
        if pending.get("surname") and not ext["entities"]["driver_id"]:
            state.pending = pending  # keep waiting for a usable name
            return say(f"I still don't know which {pending['surname'].title()} you mean. Please type the full name.")
        intent, question = pending["intent"], f"{pending['question']} {question}"
        follow_up = pending["follow_up"] or pending.get("missing", False)
        earlier = extractor.extract(pending["question"])["entities"]
        ext["entities"] = {k: ext["entities"][k] if ext["entities"][k] is not None else earlier[k] for k in earlier}
    else:
        result = {"intent": predict_rule_based(question, state.intent), "clarify": None}
        if result["clarify"]:
            return say(result["clarify"])
        intent = result["intent"]

    turn["intent"] = intent
    if intent == "out_of_scope":  # no trace, cache untouched
        return say(REFUSAL)
    if ext["clarification"]:
        state.pending = {"intent": intent, "question": question, "surname": ext["ambiguous_surname"], "follow_up": follow_up}
        return say(ext["clarification"])

    if intent == "driver_season_stats" and ext["entities"].get("constructor_id") and not ext["entities"].get("driver_id"):
        intent = "constructor_performance"  # a team was named, not a driver
    state.intent = intent
    old_cache = dict(state.cache)
    state.cache = extractor.merge(state.cache if follow_up else {}, ext["entities"])
    # Grid and qualifying belong to this message only.
    for slot in ("grid", "quali"):
        if ext["entities"][slot] is None:
            state.cache.pop(slot, None)

    if intent == "podium_prediction":
        prefill()
        state.next_view = "Podium prediction"
        return say("Opened the prediction view with your details filled in.")

    try:
        ret = retriever.execute(intent, state.cache, question)
        named = any(ext["entities"].get(k) for k in ("driver_id", "constructor_id", "circuit_id", "race_id", "year", "start_year", "end_year"))
        if ret["missing"] and not follow_up and not named:  # fill gaps only when the message named no entity
            retry = extractor.merge(old_cache, ext["entities"])
            ret_retry = retriever.execute(intent, retry, question)
            if not ret_retry["missing"]:
                state.cache, ret = retry, ret_retry
    except Exception as exc:
        return say(f"Knowledge graph query failed: {type(exc).__name__}: {exc}")
    if ret["missing"]:
        state.pending = {"intent": intent, "question": question, "follow_up": follow_up, "missing": True}
        return say(f"Please tell me {' and '.join(ret['missing'])}.")

    turn.update({k: ret[k] for k in ("template", "cypher", "params", "records")}, entities=dict(state.cache))
    trace = {"intent": intent, "entities": dict(state.cache), **ret}
    if not ret["records"]:
        return say("The knowledge graph has no data for that question.", trace=trace)

    prompt = build_grounded_prompt(question, intent, state.cache, ret["records"], few_shot)
    answers = [llm.generate(prompt, m, ret["records"]) for m in (model_a, model_b)]
    for a in answers:
        llm.log_turn({"user_message": question, "intent": intent, "entities": state.cache, "template": ret["template"],
                      "cypher": ret["cypher"], "params": ret["params"], "records": ret["records"], "prompt": prompt, **a})
    say(None, answers=answers, trace=trace)

def subgraph(records):
    """Each row is drawn through its Result (or PitStop) node, following the schema directions."""
    nodes, edges = {}, []
    for i, row in enumerate(records, 1):
        if "Driver" not in row:
            continue
        pit = "Lap" in row
        hub = f"{'PitStop' if pit else 'Result'} {i}"
        nodes[hub] = hub.split()[0]
        nodes[row["Driver"]] = "Driver"
        edges.append((hub, "BY_DRIVER", row["Driver"]))
        race = f"{row['Year']} {row['Race']}" if "Race" in row else None
        if race:
            nodes[race] = "Race"
            edges.append((hub, "FOR_RACE", race))
        if "Constructor" in row:
            nodes[row["Constructor"]] = "Constructor"
            edges.append((hub, "FOR_CONSTRUCTOR", row["Constructor"]))
        if "Circuit" in row:
            if not race:
                race = f"Races at {row['Circuit']}"
                nodes[race] = "Race (aggregated)"
                edges.append((hub, "FOR_RACE", race))
            nodes[row["Circuit"]] = "Circuit"
            edges.append((race, "AT_CIRCUIT", row["Circuit"]))
    edges = list(dict.fromkeys(edges))
    if not edges:
        return
    graph = nx.DiGraph()
    graph.add_edges_from((a, b, {"rel": r}) for a, r, b in edges)
    fig, ax = plt.subplots(figsize=(9, 5))
    pos = nx.spring_layout(graph, seed=42, k=1.2)
    nx.draw(graph, pos, ax=ax, with_labels=True, node_color="#9ecae1", font_size=7)
    nx.draw_networkx_edge_labels(graph, pos, nx.get_edge_attributes(graph, "rel"), font_size=6, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    st.write("**Nodes**")
    st.dataframe([{"node": n, "label": label} for n, label in nodes.items()])
    st.write("**Edges**")
    st.dataframe([{"source": a, "relationship": r, "target": b} for a, r, b in edges])
    st.code("\n".join(f"({nodes[a]} '{a}')-[:{r}]->({nodes[b]} '{b}')" for a, r, b in edges), language="cypher")

def chat_view():
    st.header("Chat")
    question = st.chat_input("Ask a Formula 1 question")
    if question:
        handle(question)
        cache_box.json(state.cache)
        if state.get("next_view"):
            st.rerun()
    for msg in state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("text"):
                st.write(msg["text"])
            for col, a in zip(st.columns(2) if msg.get("answers") else [], msg.get("answers", [])):
                col.caption(f"Model: {a['model']}")
                col.write(a["answer"])
            tr = msg.get("trace")
            if tr:
                with st.expander("Retrieval trace"):
                    st.write("**Intent:**", tr["intent"], " **Template:**", tr["template"])
                    st.write("**Entities:**", tr["entities"])
                    st.code(tr["cypher"], language="cypher")
                    st.write("**Parameters:**", tr["params"])
                    st.write("**Raw results:**")
                    st.json(tr["records"])
                    if tr["graphical"]:
                        subgraph(tr["records"])

def prediction_view():
    st.header("Podium prediction")
    values = {}
    for name in features.INPUTS:
        if f"in_{name}" not in state:            # form opened directly, or its state was cleared
            state[f"in_{name}"] = default_value(name)
            state.defaulted.add(name)
    with st.form("predict"):
        cols = st.columns(2)
        for i, (name, (label, low, high, step, help_text)) in enumerate(features.INPUTS.items()):
            col = cols[i % 2]
            # No min/max on the widget: out-of-range values must be refused with a message, not clipped.
            values[name] = col.number_input(f"{label} ({low} to {high})", step=float(step), value=None, key=f"in_{name}", help=help_text,
                                            format="%.0f" if isinstance(step, int) else "%.4f")
            if name in state.defaulted:
                col.caption(":gray[Default value (not supplied by you); you can edit it]")
        submitted = st.form_submit_button("Predict")
    if not submitted:
        return
    missing = [f"{features.INPUTS[n][0]} is missing: enter a value between {features.INPUTS[n][1]} and {features.INPUTS[n][2]}."
               for n, v in values.items() if v is None]
    errors = missing or features.validate(values)
    if errors:
        for e in errors:
            st.error(e)
        llm.log_turn({"user_message": "prediction form", "intent": "podium_prediction", "features": values,
                      "answer": " ".join(errors), "model": None})
        return
    out = predictor.predict_and_explain(values)
    info = state.info
    a, b, c = st.columns(3)
    a.metric("Podium probability", f"{out['probability']:.1%}")
    b.metric("Prediction", out["predicted_class"], help=f"Threshold {predictor.threshold:.3f}")
    c.metric("Actual finish", f"P{info['actual_finish']}" if info and info["actual_finish"] else "Not known")
    facts = []
    if info:
        try:
            facts = retriever.get_pre_race_facts(info["driver_id"], info["constructor_id"], info["circuit_id"], info["date"])
        except Exception:
            st.caption("Knowledge graph facts could not be retrieved.")
    prompt = build_explanation_prompt(out["readable_features"], out["probability"], out["predicted_class"],
                                      out["contributions"], predictor.global_shap, facts)
    answer = llm.generate(prompt, model_a, out["contributions"])
    llm.log_turn({"user_message": "prediction form", "intent": "podium_prediction", "entities": state.cache,
                  "template": "get_pre_race_facts" if info else None, "cypher": None, "params": info,
                  "records": facts, "prompt": prompt, "features": values, "probability": out["probability"], **answer})
    left, right = st.columns(2)
    left.subheader("Local SHAP explanation")
    left.pyplot(out["figure"])
    plt.close(out["figure"])
    right.subheader(f"Explanation ({model_a})")
    right.write(answer["answer"])

chat_view() if state.view == "Chat" else prediction_view()