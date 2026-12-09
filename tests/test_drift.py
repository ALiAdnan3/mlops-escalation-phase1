"""serving/drift.py: profile building, PSI/KS, the alert rule, and the committed reference file."""
import json
from pathlib import Path

import numpy as np
import pytest

from serving import drift

ROOT = Path(__file__).resolve().parents[1]


def _rows(n, seed, qlen=(5, 15), top1=0.8, rate=0.25):
    rng = np.random.default_rng(seed)
    return [{"ts": 0, "qlen_tokens": int(rng.integers(*qlen)), "qlen_chars": int(rng.integers(qlen[0] * 5, qlen[1] * 5)),
             "top1": round(float(rng.normal(top1, 0.05)), 4), "gap12": round(float(abs(rng.normal(0.02, 0.01))), 4),
             "probability": round(float(rng.random()), 4), "escalate": int(rng.random() < rate)} for _ in range(n)]


@pytest.fixture(scope="module")
def reference():
    return drift.build_reference(_rows(4000, 0))


def test_reference_bins_are_consistent(reference):
    assert reference["n"] == 4000 and set(reference["features"]) == set(drift.FEATURES)
    for f in reference["features"].values():
        assert len(f["ref_frac"]) == len(f["edges"]) + 1 and abs(sum(f["ref_frac"]) - 1) < 1e-4
        assert all(x > 0 for x in f["ref_frac"]) and f["edges"] == sorted(f["edges"])


def test_make_row_matches_contract():
    row = drift.make_row("where is my order", {"matches": [{"score": 0.9}, {"score": 0.85}], "probability": 0.1,
                                               "escalate": False}, 7)
    assert row == {"ts": 7, "qlen_tokens": 4, "qlen_chars": 17, "top1": 0.9, "gap12": 0.05, "probability": 0.1,
                   "escalate": 0}


def test_same_distribution_does_not_alert(reference):
    out = drift.compute_drift(reference, _rows(200, 1))
    assert not out["alert"] and max(f["psi"] for f in out["features"].values()) < 0.2


def test_shifted_inputs_alert(reference):
    out = drift.compute_drift(reference, _rows(200, 2, qlen=(20, 40), top1=0.65))
    assert out["alert"]
    assert out["features"]["qlen_tokens"]["drifted"] and out["features"]["top1"]["drifted"]
    assert out["features"]["qlen_tokens"]["ks_p"] < 0.001


def test_one_drifted_feature_is_not_enough(reference):
    rows = _rows(200, 3)
    for r in rows:
        r["top1"] = 0.5
    out = drift.compute_drift(reference, rows)
    assert out["features"]["top1"]["drifted"] and not out["alert"]


def test_escalation_rate_shift_alone_alerts(reference):
    out = drift.compute_drift(reference, _rows(200, 4, rate=0.6))
    assert out["alert"] and out["escalation_rate"]["shift"] > 0.10


def test_small_window_reports_nothing_and_never_alerts(reference):
    out = drift.compute_drift(reference, _rows(49, 5, qlen=(30, 40), rate=1.0))
    assert not out["alert"] and out["window_size"] == 49
    assert all(f == {"psi": 0.0, "ks_p": 1.0, "drifted": False} for f in out["features"].values())


def test_malformed_rows_and_empty_window(reference):
    assert drift.compute_drift(reference, [])["alert"] is False
    drift.compute_drift(reference, [{"escalate": 1}, {"top1": "x"}, {}] * 40)          # must not raise


def test_psi_is_zero_for_identical_and_finite_for_empty_bins():
    assert drift.psi([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert 0 < drift.psi([0.5, 0.5], [1.0, 0.0]) < 20


def test_committed_reference_matches_the_committed_encoder():
    ref = drift.load_reference()
    meta = json.loads((ROOT / "serving" / "assets" / "encoder_meta.json").read_text(encoding="utf-8"))
    assert ref is not drift.STUB_REFERENCE, "serving/assets/reference.json is missing"
    assert ref["source"]["encoder_sha256"] == meta["sha256"]["encoder.onnx"], (
        "the encoder changed: rerun scripts/build_reference.py")
