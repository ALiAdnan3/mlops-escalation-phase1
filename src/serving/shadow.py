"""Shadow deployment: score live traffic with a candidate model without serving its answers.

Offline gates use a fixed test set; shadowing shows how the candidate behaves on *today's* traffic
before it is trusted. The API scores each request with the champion (served) and, after the response
has gone out, with the shadow model (SHADOW_MODEL_URI, normally the `challenger` alias). Only the
comparison is recorded:
  support_shadow_predictions_total{agreement="agree|disagree"}
  support_shadow_probability_delta    |p_shadow - p_champion|
Grafana then shows how often the two would decide differently. The user never waits for the shadow
(FastAPI background task), and a missing alias just means "no shadow right now".
"""
from __future__ import annotations

import logging

from prometheus_client import Counter, Histogram

from src.common.tracing import span
from src.serving.model_store import ModelStore

log = logging.getLogger("shadow")

SHADOW_PREDICTIONS = Counter("support_shadow_predictions_total", "Shadow-model decisions vs the champion",
                             ["agreement"])
SHADOW_DELTA = Histogram("support_shadow_probability_delta", "|p_shadow - p_champion| per request",
                         buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])


class Shadow:
    def __init__(self, model_uri: str):
        self.store = ModelStore(model_dir=None, model_uri=model_uri, publish_info=False)

    def refresh(self) -> None:
        """Follow the alias; no alias (e.g. the challenger was just promoted) means no shadow."""
        try:
            self.store.refresh()
        except Exception as e:
            # alias deleted -> stop shadowing; anything else (registry blip) -> keep the loaded model
            if "RESOURCE_DOES_NOT_EXIST" in str(getattr(e, "error_code", "")) or "not found" in str(e).lower():
                if self.store.ready:
                    log.info("shadow alias gone; shadowing paused")
                self.store.clear()
            else:
                log.warning("shadow refresh failed (%s); keeping the current shadow model", type(e).__name__)

    def compare(self, query: str, champion: dict) -> None:
        model, info = self.store.current()
        if model is None:
            return
        try:
            with span("shadow.predict", model_version=str(info.get("model_version"))):
                shadow = model.predict([query])[0]
        except Exception:
            log.exception("shadow prediction failed")      # never affects the user
            return
        agree = shadow["escalate"] == champion["escalate"]
        SHADOW_PREDICTIONS.labels("agree" if agree else "disagree").inc()
        SHADOW_DELTA.observe(abs(shadow["probability"] - champion["probability"]))
