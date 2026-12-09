"""Minimal MLflow registry client over REST (stdlib only). Owner: C.

Why not `mlflow`: it pulls a large dependency tree into a Vercel bundle that is limited to 500 MB. The
service only needs to (1) resolve a model version, (2) find the head file in its run, (3) download it.

Auth: HTTP basic with the DagsHub username and token (the same pair `resolve_tracking_uri` uses).
Download is tried through (a) the tracking server's artifact proxy `/api/2.0/mlflow-artifacts/...`,
(b) the classic `/get-artifact` endpoint, (c) the `mlflow` package if it happens to be installed.
`python -m serving.head --probe` prints which one works against the real server.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

log = logging.getLogger("serving.registry")


class RegistryError(RuntimeError):
    pass


class _NoAuthOnForeignRedirect(urllib.request.HTTPRedirectHandler):
    """Do not forward the Authorization header to another host (artifact stores reject it / it would leak)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc:
            new.headers.pop("Authorization", None)
        return new


class Registry:
    def __init__(self, tracking_uri: str, username: str | None = None, token: str | None = None,
                 timeout: float = 20.0, opener=None):
        if not tracking_uri:
            raise RegistryError("no tracking URI")
        self.base = tracking_uri.rstrip("/")
        self.timeout = timeout
        self._auth = None
        if username and token:
            self._auth = "Basic " + base64.b64encode(f"{username}:{token}".encode()).decode()
        self._open = opener or urllib.request.build_opener(_NoAuthOnForeignRedirect).open
        self.last_strategy: str | None = None

    @classmethod
    def from_env(cls, params_path: str | Path | None = None, **kw) -> "Registry":
        """Tracking URI from params.yaml (train.tracking_uri), credentials from DAGSHUB_USERNAME/TOKEN.
        MLFLOW_TRACKING_URI is ignored on purpose: the deployment does not set it."""
        import yaml
        params_path = params_path or Path(__file__).resolve().parents[1] / "params.yaml"
        cfg = yaml.safe_load(Path(params_path).read_text(encoding="utf-8"))
        uri = (cfg.get("train") or {}).get("tracking_uri") or (cfg.get("baseline") or {}).get("tracking_uri")
        return cls(uri, os.environ.get("DAGSHUB_USERNAME"), os.environ.get("DAGSHUB_TOKEN"), **kw)

    # ---- low level ---------------------------------------------------------------------------
    def _request(self, url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "escalation-serving"})
        if self._auth:
            req.add_header("Authorization", self._auth)
        try:
            with self._open(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raise RegistryError(f"GET {urllib.parse.urlparse(url).path} -> HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RegistryError(f"GET {urllib.parse.urlparse(url).path} failed: {exc}") from exc

    def _json(self, endpoint: str, /, **params) -> dict:
        url = f"{self.base}{endpoint}?{urllib.parse.urlencode(params)}"
        try:
            return json.loads(self._request(url))
        except ValueError as exc:
            raise RegistryError(f"GET {endpoint}: response is not JSON") from exc

    # ---- registry ----------------------------------------------------------------------------
    def model_version(self, name: str, version: str) -> dict:
        """{version, run_id, tags: {k: v}, ...}"""
        mv = self._json("/api/2.0/mlflow/model-versions/get", name=name, version=str(version))["model_version"]
        mv["tags"] = _tags(mv.get("tags"))
        return mv

    def alias(self, name: str, alias: str) -> dict:
        mv = self._json("/api/2.0/mlflow/registered-models/alias", name=name, alias=alias)["model_version"]
        mv["tags"] = _tags(mv.get("tags"))
        return mv

    def run(self, run_id: str) -> dict:
        return self._json("/api/2.0/mlflow/runs/get", run_id=run_id)["run"]

    def list_artifacts(self, run_id: str, path: str = "") -> list[dict]:
        params = {"run_id": run_id}
        if path:
            params["path"] = path
        return self._json("/api/2.0/mlflow/artifacts/list", **params).get("files", [])

    def find_artifact(self, run_id: str, filename: str, root: str = "model", max_dirs: int = 25) -> str:
        """Breadth-first search for `filename` under `root` in the run's artifacts -> its path."""
        todo, seen = [root], 0
        while todo and seen < max_dirs:
            d = todo.pop(0)
            seen += 1
            for f in self.list_artifacts(run_id, d):
                p = f["path"]
                if f.get("is_dir"):
                    todo.append(p)
                elif p.rsplit("/", 1)[-1] == filename:
                    return p
        raise RegistryError(f"{filename} not found under {root}/ in run {run_id}")

    # ---- download ----------------------------------------------------------------------------
    def download(self, run_id: str, artifact_path: str, dest: str | Path) -> Path:
        """Fetch one artifact file to `dest` (written atomically). Raises RegistryError listing each attempt."""
        errors: list[str] = []
        data: bytes | None = None
        for label, fn in (("mlflow-artifacts", self._via_proxy), ("get-artifact", self._via_get_artifact),
                          ("mlflow-package", self._via_mlflow)):
            try:
                data = fn(run_id, artifact_path)
            except RegistryError as exc:
                errors.append(f"{label}: {exc}")
                continue
            self.last_strategy = label
            break
        if data is None:
            raise RegistryError("download failed; " + "; ".join(errors))
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return dest

    def _via_proxy(self, run_id: str, artifact_path: str) -> bytes:
        root = self.run(run_id)["info"].get("artifact_uri", "")
        if not root.startswith("mlflow-artifacts:"):
            raise RegistryError(f"run artifact_uri is {root.split(':', 1)[0]}:, not the tracking-server proxy")
        rel = root[len("mlflow-artifacts:"):].lstrip("/")
        quoted = urllib.parse.quote(f"{rel}/{artifact_path}".strip("/"))
        return self._request(f"{self.base}/api/2.0/mlflow-artifacts/artifacts/{quoted}")

    def _via_get_artifact(self, run_id: str, artifact_path: str) -> bytes:
        q = urllib.parse.urlencode({"path": artifact_path, "run_uuid": run_id})
        return self._request(f"{self.base}/get-artifact?{q}")

    def _via_mlflow(self, run_id: str, artifact_path: str) -> bytes:
        try:
            import mlflow
            import tempfile
        except ImportError as exc:
            raise RegistryError("mlflow is not installed") from exc
        prev = mlflow.get_tracking_uri()
        try:
            mlflow.set_tracking_uri(self.base)
            with tempfile.TemporaryDirectory() as tmp:
                local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=artifact_path, dst_path=tmp)
                return Path(local).read_bytes()
        except Exception as exc:  # noqa: BLE001 - any client failure is one more failed strategy
            raise RegistryError(str(exc)) from exc
        finally:
            mlflow.set_tracking_uri(prev)


def _tags(raw) -> dict:
    """REST returns tags as [{key, value}]; the client library as a dict. -> dict."""
    if isinstance(raw, dict):
        return dict(raw)
    return {t["key"]: t["value"] for t in (raw or [])}
