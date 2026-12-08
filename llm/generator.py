import json
import os
import time
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

AVAILABLE_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

FEW_SHOT = """Worked example 1:
Rows: [{"Driver": "Driver A", "From_Season": 2001, "To_Season": 2001, "Points": 40.0, "Wins": 2}]
Answer: In the 2001 season, Driver A scored 40.0 points and won 2 times (Grand Prix results only; sprints excluded).

Worked example 2:
Rows: [{"Driver": "Driver B", "Circuit": "Circuit X", "Entries": 3, "Wins": 0}]
Question: How many poles did Driver B take at Circuit X?
Answer: The retrieved data does not include pole positions, so I can't say. It shows 3 entries and 0 wins for Driver B at Circuit X.
"""

def build_grounded_prompt(question, intent, entities, records, few_shot=False):
    return "\n".join([
        "Persona: You are a careful Formula 1 data analyst who only reports verified database facts.",
        FEW_SHOT if few_shot else "",
        "Context:",
        f"Question: {question}",
        f"Intent: {intent}",
        f"Entities: {json.dumps(entities, ensure_ascii=False)}",
        f"Rows: {json.dumps(records, default=str, ensure_ascii=False)}",
        "",
        "Task: Answer conversationally and precisely using ONLY the rows. Quote numbers and names exactly. "
        "Do not add any count or name that is not in the context. If the rows are not enough, say so. "
        "State the scope of the figures (the seasons covered; Grand Prix results only, sprint races excluded). "
        "When rows are ranked (fastest, slowest, most, top), the first row is the answer. "
        "Write plain words, never raw column names such as Places_Gained or From_Season.",
        "Quote ratios exactly as given (for example 0.6728); do not convert them to percentages."
    ])

def contribution_lines(contribs):
    """One plain sentence per feature, with the effect already in percentage points."""
    lines = []
    for c in contribs:
        pts = float(c["shap_contribution"]) * 100
        if abs(pts) < 0.05:
            how = "has no effect on the probability"
        else:
            how = f"{'pushes the probability up' if pts > 0 else 'pushes the probability down'} by {abs(pts):.1f} percentage points"
        lines.append(f"- {c['feature']} (value {c['value']}): {how}")
    return "\n".join(lines)

def build_explanation_prompt(features, prob, pred_class, contribs, global_shap, facts):
    return "\n".join([
        "Persona: You are a Formula 1 analyst explaining a model's output to a non-technical fan.",
        "Context:",
        f"Feature meanings and values: {json.dumps(features, default=str, ensure_ascii=False)}",
        f"Podium probability: {prob:.1%}. Predicted class: {pred_class}.",
        "Local SHAP contributions, largest first (already in percentage points of podium probability):",
        contribution_lines(contribs),
        f"Milestone 1 global importance: {json.dumps(global_shap, default=str, ensure_ascii=False)}",
        f"Pre-race knowledge graph facts: {json.dumps(facts, default=str, ensure_ascii=False)}",
        "",
        "Task: Say which features pushed the probability up and which pushed it down, and roughly how much. "
        "Name each feature with its readable label and quote the percentage points exactly as listed above; "
        "never convert, round differently or invent a number. Keep the order of size, and leave out features "
        "that have no effect. These are things the model relies on, NOT causes of a podium. "
        "Invent no feature, value or fact. Keep it under 150 words.",
    ])

def facts_as_text(records):
    """Plain reading of retrieved rows, used when the model call fails."""
    return "\n".join("- " + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in r.items()) for r in records)

class LLMRunner:
    def __init__(self, log_path="evaluation/turn_logs.jsonl"):
        key = os.getenv("GROQ_API_KEY")
        self.client = None
        if key:
            from groq import Groq
            self.client = Groq(api_key=key, timeout=30, max_retries=8)
        self.log_path = log_path

    def generate(self, prompt, model_id, records):
        start = time.time()
        out = {"model": model_id, "error": None, "input_tokens": 0, "output_tokens": 0}
        try:
            resp = self.client.chat.completions.create(model=model_id, temperature=0.0,
                                                       messages=[{"role": "user", "content": prompt}])
            text = (resp.choices[0].message.content or "").split("</think>")[-1].strip()
            if not text:
                raise ValueError("empty answer")
            out.update(answer=text, input_tokens=resp.usage.prompt_tokens, output_tokens=resp.usage.completion_tokens)
        except Exception:
            out.update(answer=f"API connection error\n\n{facts_as_text(records)}", error="API connection error")
        out["latency_sec"] = round(time.time() - start, 3)
        return out

    def log_turn(self, payload):
        payload = {**payload, "timestamp": datetime.now(timezone.utc).isoformat()}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")