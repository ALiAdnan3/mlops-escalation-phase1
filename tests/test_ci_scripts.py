"""CI/CD helpers and workflow files (B): smoke test, head-load probe, Vercel bundle, CI report."""
from __future__ import annotations

import json
import re
import socket
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts import check_head_load, ci_report, smoke_test, vercel_bundle

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


# ---------------------------------------------------------------- vercel_bundle
def test_bundle_contains_only_the_service(tmp_path):
    out = tmp_path / "bundle"
    files = vercel_bundle.build(out)
    assert "serving/app.py" in files and "pyproject.toml" in files and "vercel.json" in files
    assert "src/model.py" in files and "params.yaml" in files and "configs/labels.yaml" in files
    for f in files:
        assert not f.startswith(("tests/", "data/", "models/", ".github/", "docs/", "build/")), f
        assert "__pycache__" not in f and not f.endswith((".pyc", ".dvc")), f
        assert f != "requirements.txt", "the training requirements (torch) must not reach Vercel"
        if f.startswith("src/"):
            assert f.endswith(".py"), f
    assert "serving/stub_server.py" not in files


def test_bundle_pyproject_matches_serving_requirements(tmp_path):
    out = tmp_path / "bundle"
    vercel_bundle.build(out)
    proj = tomllib.loads((out / "pyproject.toml").read_text(encoding="utf-8"))
    reqs = vercel_bundle.read_requirements(ROOT / "serving" / "requirements.txt")
    assert proj["project"]["dependencies"] == reqs
    assert proj["project"]["requires-python"] == "==3.12.*"
    assert proj["tool"]["vercel"]["entrypoint"] == "serving.app:app"
    assert not any(r.split("=")[0].strip().lower() in {"torch", "sentence-transformers", "dvc"} for r in reqs)


def test_bundle_rebuild_keeps_vercel_link(tmp_path):
    out = tmp_path / "bundle"
    vercel_bundle.build(out)
    (out / ".vercel").mkdir()
    (out / ".vercel" / "project.json").write_text("{}", encoding="utf-8")
    (out / "stale.txt").write_text("x", encoding="utf-8")
    vercel_bundle.build(out)
    assert (out / ".vercel" / "project.json").exists() and not (out / "stale.txt").exists()


def test_bundle_refuses_repo_root():
    with pytest.raises(ValueError):
        vercel_bundle.build(ROOT)
    with pytest.raises(ValueError):
        vercel_bundle.build(ROOT.parent)


def test_read_requirements_strips_comments(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text("# c\nfoo==1  # why\n\nbar ; python_version >= '3.12'\n", encoding="utf-8")
    assert vercel_bundle.read_requirements(p) == ["foo==1", "bar ; python_version >= '3.12'"]
    p.write_text("-r other.txt\n", encoding="utf-8")
    with pytest.raises(ValueError):
        vercel_bundle.read_requirements(p)


def test_vercel_json_turns_off_git_deploys():
    cfg = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert cfg["git"]["deploymentEnabled"] is False


def test_vercel_json_pins_the_fastapi_preset():
    # A project created with the CLI has preset "Other": vercel build then emits static files only, no function.
    assert json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))["framework"] == "fastapi"


# ---------------------------------------------------------------- check_head_load
def _tiny_head(path: Path) -> None:
    import joblib
    from sklearn.linear_model import LogisticRegression

    from src.model import RetrievalEscalationModel

    rng = np.random.default_rng(0)
    kb = rng.normal(size=(30, 8)).astype(np.float32)
    kb /= np.linalg.norm(kb, axis=1, keepdims=True)
    intents = np.array(["a", "b", "c"] * 10)
    m = RetrievalEscalationModel(None, 0.4, kb, intents, {}, "retr+emb", 3)
    q = rng.normal(size=(40, 8)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    X = m.features([f"q {i}" for i in range(40)], emb=q)
    m.classifier = LogisticRegression().fit(X, rng.integers(0, 2, 40))
    joblib.dump(m, path)


def test_head_probe_roundtrip(tmp_path, capsys):
    model, probe = tmp_path / "head.joblib", tmp_path / "probe.json"
    _tiny_head(model)
    assert check_head_load.main(["dump", "--model", str(model), "--out", str(probe)]) == 0
    data = json.loads(probe.read_text(encoding="utf-8"))
    assert data["n"] == 30 and data["class"] == "RetrievalEscalationModel" and len(data["proba"]) == 30
    assert check_head_load.main(["compare", "--model", str(model), "--probe", str(probe)]) == 0
    assert "PASS" in capsys.readouterr().out


def test_head_probe_detects_differences(tmp_path, capsys):
    model, probe = tmp_path / "head.joblib", tmp_path / "probe.json"
    _tiny_head(model)
    check_head_load.main(["dump", "--model", str(model), "--out", str(probe)])
    data = json.loads(probe.read_text(encoding="utf-8"))
    data["proba"] = [1.0 - p for p in data["proba"]]
    probe.write_text(json.dumps(data), encoding="utf-8")
    assert check_head_load.main(["compare", "--model", str(model), "--probe", str(probe)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_head_probe_load_failure_is_a_fail(tmp_path, capsys):
    bad = tmp_path / "broken.joblib"
    bad.write_bytes(b"not a pickle")
    assert check_head_load.main(["dump", "--model", str(bad), "--out", str(tmp_path / "p.json")]) == 1
    assert "could not load" in capsys.readouterr().out


def test_compare_flags_threshold_and_flips():
    ref = {"class": "X", "threshold": 0.5, "n": 2, "proba": [0.49, 0.9]}
    assert check_head_load.compare(ref, dict(ref)) == []
    errs = check_head_load.compare(ref, {**ref, "proba": [0.51, 0.9]})
    assert any("flipped" in e for e in errs)
    assert check_head_load.compare(ref, {**ref, "threshold": 0.6})


# ---------------------------------------------------------------- smoke_test (against real servers)
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app) -> tuple[str, object]:
    import uvicorn

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server


def test_smoke_passes_against_the_app(monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    from serving.app import create_app
    from serving.head import StubHead
    from serving.onnx_encoder import HashEncoder

    base, server = _serve(create_app(redis=None, head=StubHead(), encoder=HashEncoder()))
    try:
        results = smoke_test.run(base, attempts=3, delay=0.2)
    finally:
        server.should_exit = True
    failed = [(n, d) for n, ok, d in results if not ok]
    assert not failed, failed
    assert len(results) == 5


def test_smoke_fails_on_a_broken_service():
    from fastapi import FastAPI

    bad = FastAPI()

    @bad.get("/health")
    def health():
        return {"status": "ok", "model": {"version": "1", "data_version": "x"}}

    @bad.post("/predict")
    def predict():
        return {"escalate": "yes", "probability": 3}

    @bad.post("/reply")
    def reply():
        return {"reply": "Your order {{Order Number}} is late"}

    base, server = _serve(bad)
    try:
        results = dict((n, ok) for n, ok, _ in smoke_test.run(base, attempts=3, delay=0.2))
    finally:
        server.should_exit = True
    assert results["GET /health is 200 with a model"]
    assert not results["POST /predict returns a decision"]
    assert not results["POST /predict blank query is 422"]
    assert not results["POST /reply returns clean text"]
    assert not results["GET /metrics without token is 401"]  # 404 here, not 401


def test_smoke_reports_unreachable_service():
    results = smoke_test.run(f"http://127.0.0.1:{_free_port()}", attempts=2, delay=0.1)
    assert len(results) == 1 and not results[0][1]
    assert smoke_test.main(["--url", f"http://127.0.0.1:{_free_port()}", "--attempts", "1"]) == 1


def test_smoke_waits_for_a_late_model(monkeypatch):
    replies = [(200, {"status": "degraded", "model": None})] * 3 + [(200, {"status": "ok", "model": {"version": "5"}})]
    calls = []

    def fake(base, method, path, body=None, timeout=30.0):
        calls.append(path)
        return replies[min(len(calls) - 1, len(replies) - 1)]

    monkeypatch.setattr(smoke_test, "request", fake)
    status, health = smoke_test.wait_model("http://x", 200, {"model": None}, model_wait=5, delay=0.01)
    assert status == 200 and smoke_test.has_model(health) and len(calls) == 4


def test_smoke_model_wait_gives_up(monkeypatch):
    monkeypatch.setattr(smoke_test, "request", lambda *a, **k: (200, {"model": None}))
    status, health = smoke_test.wait_model("http://x", 200, {"model": None}, model_wait=0.05, delay=0.01)
    assert status == 200 and not smoke_test.has_model(health)
    # not up at all: no model wait, the start-up retries already failed
    assert smoke_test.wait_model("http://x", 0, "refused", model_wait=5, delay=0.01) == (0, "refused")


def test_smoke_retries_503_from_a_loading_instance(monkeypatch):
    replies = iter([(503, {"detail": "model not ready"}), (503, {"detail": "model not ready"}), (200, {"ok": 1})])
    monkeypatch.setattr(smoke_test, "request", lambda *a, **k: next(replies))
    assert smoke_test.call_ready("http://x", "POST", "/reply", {}, wait=5, delay=0.01) == (200, {"ok": 1})
    monkeypatch.setattr(smoke_test, "request", lambda *a, **k: (503, {"detail": "model not ready"}))
    assert smoke_test.call_ready("http://x", "POST", "/reply", {}, wait=0, delay=0.01)[0] == 503


def test_cd_smoke_waits_for_the_model():
    assert "--model-wait" in (ROOT / ".github/workflows/cd.yml").read_text(encoding="utf-8")


def test_check_prediction():
    good = {"escalate": False, "probability": 0.2, "threshold": 0.37, "intent": "track_order",
            "matches": [{}], "model": {"version": "3"}}
    assert smoke_test.check_prediction(good) == []
    assert smoke_test.check_prediction({**good, "probability": 1.5})
    assert smoke_test.check_prediction({**good, "escalate": 1})
    assert smoke_test.check_prediction("nope")


# ---------------------------------------------------------------- ci_report
NEEDS_OK = {j: {"result": "success", "outputs": {}} for j, _ in ci_report.CHECKS}


def test_report_all_green(tmp_path):
    (tmp_path / "tests.txt").write_text("187 passed in 40s\n", encoding="utf-8")
    md, ok = ci_report.build(NEEDS_OK, tmp_path, "abcdef123")
    assert ok and md.startswith(ci_report.MARKER)
    assert "All checks passed." in md and "187 passed" in md and "`abcdef1`" in md


def test_report_stub_gate_is_never_plain_green(tmp_path):
    (tmp_path / "gate.json").write_text(json.dumps({"stub": True}), encoding="utf-8")
    (tmp_path / "parity.log").write_text("STUB check_parity: not implemented\n", encoding="utf-8")
    md, ok = ci_report.build(NEEDS_OK, tmp_path)
    assert ok
    assert "⚠️" in md and "STUB gate and parity" in md and "some are stubs" in md


def test_report_failure(tmp_path):
    needs = {**NEEDS_OK, "gate": {"result": "failure", "outputs": {}}}
    (tmp_path / "gate.json").write_text(json.dumps({"passed": False, "metrics": {"f1": 0.81}}), encoding="utf-8")
    md, ok = ci_report.build(needs, tmp_path)
    assert not ok and "❌" in md and "Some checks failed" in md
    assert "metrics.f1 | 0.81" in md


def test_report_cli(tmp_path):
    n = tmp_path / "needs.json"
    n.write_text(json.dumps(NEEDS_OK), encoding="utf-8")
    out = tmp_path / "r.md"
    assert ci_report.main(["--needs", str(n), "--dir", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith(ci_report.MARKER)


# ---------------------------------------------------------------- workflow files
def _wf(name: str) -> dict:
    d = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    d["on"] = d.pop(True, d.get("on"))  # YAML 1.1 reads the key `on` as True
    return d


def _uses(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "uses":
                yield v
            yield from _uses(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _uses(v)


@pytest.mark.parametrize("path", sorted((ROOT / ".github").rglob("*.yml")), ids=lambda p: p.name)
def test_actions_pinned_to_commit_sha(path):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    for ref in _uses(doc):
        if ref.startswith("./"):
            assert (ROOT / ref).exists(), ref
        else:
            assert re.fullmatch(r"[\w.-]+/[\w.-]+(/[\w./-]+)?@[0-9a-f]{40}", ref), f"{path.name}: unpinned {ref}"


def test_ci_report_needs_every_job():
    ci = _wf("ci.yml")
    jobs = set(ci["jobs"]) - {"report"}
    assert set(ci["jobs"]["report"]["needs"]) == jobs
    assert ci["jobs"]["report"]["if"] == "always()"
    assert {j for j, _ in ci_report.CHECKS} == jobs
    assert "pull_request" in ci["on"] and "workflow_call" in ci["on"]


def test_ci_calls_the_contract_clis():
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert "python -m src.gate --candidate" in text and "--benchmark benchmarks/production.json" in text
    assert "python scripts/check_parity.py" in text
    assert "dvc status --json" in text


def test_cd_deploys_only_after_ci():
    cd = _wf("cd.yml")
    assert cd["on"]["push"]["branches"] == ["main"]
    assert cd["jobs"]["ci"]["uses"] == "./.github/workflows/ci.yml"
    for job in ("deploy", "ghcr"):
        assert cd["jobs"][job]["needs"] == "ci"
    steps = " ".join(s.get("run", "") for s in cd["jobs"]["deploy"]["steps"])
    assert "vercel deploy --prebuilt --prod" in steps and "smoke_test.py" in steps
    assert cd["concurrency"]["cancel-in-progress"] is False


def test_no_secret_values_in_workflows():
    for p in (ROOT / ".github").rglob("*.yml"):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})", text), p


# ---------------------------------------------------------------- Dockerfile.serve
def test_dockerfile_serve_runs_the_same_app():
    text = (ROOT / "Dockerfile.serve").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in text
    assert "serving/requirements.txt" in text and "serving.app:app" in text
    assert "USER app" in text
    lines = (ROOT / "Dockerfile.serve.dockerignore").read_text(encoding="utf-8").splitlines()
    ignore = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    assert ignore[0] == "*", "whitelist: exclude everything first"
    for needed in ("!serving/", "!src/", "!configs/", "!params.yaml"):
        assert needed in ignore
