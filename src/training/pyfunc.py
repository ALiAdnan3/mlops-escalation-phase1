"""MLflow pyfunc wrapper so the registered model loads with plain `mlflow.pyfunc.load_model`.

The pyfunc carries the whole EscalationModel directory as an artifact. The API doesn't use this
wrapper (it downloads the same directory and loads EscalationModel directly, to get `explain()`), but
graders and other services can call the registry model without knowing our code.
"""
from __future__ import annotations

import mlflow.pyfunc
import pandas as pd


class EscalationPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from src.training.model import EscalationModel

        self.model = EscalationModel.load(context.artifacts["model_dir"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return to_frame(self.model, model_input["query"].astype(str).tolist())


def to_frame(model, queries: list[str]) -> pd.DataFrame:
    out = model.predict(queries, n_matches=1)
    return pd.DataFrame({
        "escalate": [int(r["escalate"]) for r in out],
        "probability": [r["probability"] for r in out],
        "top_intent": [r["top_matches"][0]["intent"] for r in out],
        "top_kb_id": [r["top_matches"][0]["kb_id"] for r in out],
        "top_score": [r["top_matches"][0]["score"] for r in out],
    })
