"""Holds the live EscalationModel and swaps it when the registry alias moves.

Source order: MODEL_URI (`models:/escalation-model@champion`) -> MODEL_DIR (baked into the image).
The poller asks the registry which version the alias points to; only when that changes does it
download and load the new version, then swap the reference in one assignment, so requests in flight
finish on the old model and new ones get the new model (no restart, no dropped requests).
Rollback is therefore just moving the alias back (`python -m src.registry.promote rollback`).
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from src.serving.telemetry import set_model_info
from src.training.model import EscalationModel

log = logging.getLogger("model_store")


def parse_alias_uri(uri: str) -> tuple[str, str]:
    """models:/name@alias -> (name, alias)"""
    if not uri.startswith("models:/") or "@" not in uri:
        raise ValueError(f"MODEL_URI must look like models:/<name>@<alias>, got {uri!r}")
    name, alias = uri[len("models:/"):].split("@", 1)
    return name, alias


def find_model_dir(root: Path) -> Path:
    """The pyfunc stores our directory under artifacts/; locate it by its config + embeddings."""
    for cfg in root.rglob("config.json"):
        if (cfg.parent / "kb_embeddings.npy").exists():
            return cfg.parent
    raise FileNotFoundError(f"no EscalationModel directory under {root}")


class ModelStore:
    def __init__(self, model_dir: str, model_uri: str | None):
        self.model_dir, self.model_uri = model_dir, model_uri
        # (model, info) swapped as one tuple so a request never pairs a new model with old version info
        self._current: tuple[EscalationModel | None, dict] = (None, {})
        self._lock = threading.Lock()        # one load at a time; reads don't need it

    def current(self) -> tuple[EscalationModel | None, dict]:
        return self._current

    @property
    def ready(self) -> bool:
        return self._current[0] is not None

    @property
    def info(self) -> dict:
        return self._current[1]

    def load(self) -> None:
        if self.model_uri:
            try:
                self.refresh()
                return
            except Exception:
                log.exception("registry load failed; falling back to MODEL_DIR %s", self.model_dir)
        self._swap(EscalationModel.load(self.model_dir), {"source": "local", "registry_version": None})

    def refresh(self) -> bool:
        """Load the alias's version if it changed. Returns True when a new model was swapped in."""
        if not self.model_uri:
            return False
        import mlflow

        name, alias = parse_alias_uri(self.model_uri)
        with self._lock:
            mv = mlflow.MlflowClient().get_model_version_by_alias(name, alias)
            if self.info.get("registry_version") == mv.version:
                return False
            local = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{mv.version}")
            model = EscalationModel.load(find_model_dir(Path(local)))
            self._swap(model, {"source": self.model_uri, "registry_version": mv.version, "alias": alias})
            return True

    def _swap(self, model: EscalationModel, extra: dict) -> None:
        info = {**model.version_info, **extra}
        if extra.get("registry_version"):
            info["model_version"] = f"v{extra['registry_version']}"
        self._current = (model, info)                # one reference assignment: readers see old or new
        set_model_info(info)
        log.info("model loaded", extra={"model_version": info.get("model_version")})
