import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from prediction.features import INPUTS, FeatureStore, model_row, validate

LABELS = {"log_grid": "Grid position (log scale)", "quali_eff": "Qualifying position", "grid_penalty": "Grid minus qualifying",
          "circuit_fr_rate": "Circuit front-row rate", "is_home": "Home race", "team_form": "Team recent form",
          "driver_form": "Driver recent form"}

class PodiumPredictor:
    def __init__(self, artifact_path="artifacts/podium_model.joblib", data_dir="data"):
        art = joblib.load(artifact_path)
        self.model, self.preprocessor = art["model"], art["preprocessor"]
        self.feature_names, self.threshold = art["feature_names"], float(art["threshold"])
        summary = art["global_shap_summary"]
        self.global_shap = summary.to_dict("records") if hasattr(summary, "to_dict") else summary
        self.store = FeatureStore(data_dir)
        # Same setup as Milestone 1: SHAP on the P(podium) function against 100 training rows (seed 42).
        # algorithm="exact" computes the same Shapley values without the random sampling of the permutation estimate.
        background = self.store.background()[self.feature_names]
        predict = lambda X: self.model.predict_proba(pd.DataFrame(X, columns=self.feature_names))[:, 1]
        self.explainer = shap.Explainer(predict, background, algorithm="exact")

    @staticmethod
    def balanced(contribs, n=5):
        """Top n by size, always including the strongest push up and the strongest push down."""
        chosen = contribs[:n]
        for sign in (1, -1):
            if not any(c["shap_contribution"] * sign > 0 for c in chosen):
                extra = [c for c in contribs if c["shap_contribution"] * sign > 0]
                if extra:
                    chosen = chosen[:n - 1] + [extra[0]]
        return [{"feature": c["feature"], "value": c["value"], "shap_contribution": c["shap_contribution"],
                 "effect_percentage_points": round(c["shap_contribution"] * 100, 1),
                 "direction": ("no effect" if abs(c["shap_contribution"]) < 0.0005 else
                               "pushes the probability up" if c["shap_contribution"] > 0 else "pushes the probability down")}
                for c in chosen]

    def predict_and_explain(self, values):
        errors = validate(values)
        if errors:
            raise ValueError(" ".join(errors))
        row = pd.DataFrame([model_row(values)])[self.feature_names]
        X = self.preprocessor.transform(row) if self.preprocessor is not None else row
        prob = float(self.model.predict_proba(X)[0][1])
        shap_values = np.asarray(self.explainer(X).values)[0]
        if shap_values.ndim > 1:
            shap_values = shap_values[:, 1]
        contribs = sorted(({"feature": LABELS.get(f, f), "value": round(float(row.iloc[0][f]), 4),
                            "shap_contribution": round(float(s), 4)} for f, s in zip(self.feature_names, shap_values)),
                          key=lambda c: abs(c["shap_contribution"]), reverse=True)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        top = contribs[::-1]
        ax.barh([c["feature"] for c in top], [c["shap_contribution"] for c in top],
                color=["#2e8b57" if c["shap_contribution"] > 0 else "#c0392b" for c in top])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP contribution to podium probability")
        fig.tight_layout()
        return {"probability": prob, "predicted_class": "Podium" if prob >= self.threshold else "Not Podium",
                "contributions": self.balanced(contribs), "figure": fig,
                "readable_features": {INPUTS[k][0]: values[k] for k in INPUTS}}