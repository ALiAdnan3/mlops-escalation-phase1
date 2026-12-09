"""scripts/simulate_drift.py: the val halves, determinism, labels, and the shared transforms."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("simulate_drift", ROOT / "scripts" / "simulate_drift.py")
sd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sd)


def _transform(text, scenario, rng):
    return f"{text} {scenario} {rng.randrange(1000)}"


def _frame(n, offset=0):
    rng = np.random.default_rng(offset)
    group = rng.integers(0, n // 3, size=n) + offset
    intent = np.array([f"intent{g % 4}" for g in group])
    return pd.DataFrame({"row_id": np.arange(n) + offset, "query": [f"q{i + offset}" for i in range(n)],
                         "intent": intent, "group_id": group, "label_escalate": (group % 4 == 0).astype(int)})


def test_halves_share_no_group_and_keep_every_intent():
    val = _frame(600)
    a, b = sd.halve_by_group(val, seed=1)
    assert len(a) + len(b) == len(val) and not set(a["group_id"]) & set(b["group_id"])
    assert set(a["intent"]) == set(b["intent"]) == set(val["intent"])
    assert abs(len(a) - len(b)) < 0.1 * len(val)


def test_build_is_deterministic_changes_text_only_and_keeps_test_apart():
    val, test = _frame(300), _frame(120, offset=10_000)
    one = sd.build(val, test, _transform, "mixed", 7)
    two = sd.build(val, test, _transform, "mixed", 7)
    for name in sd.FILES:
        pd.testing.assert_frame_equal(one[name], two[name])
    feedback = pd.concat([one["feedback_train"], one["feedback_val"]])
    assert sorted(feedback["row_id"]) == sorted(val["row_id"])
    assert not set(feedback["row_id"]) & set(one["test_drift"]["row_id"])
    original = val.set_index("row_id").loc[feedback["row_id"]]
    assert (feedback["label_escalate"].to_numpy() == original["label_escalate"].to_numpy()).all()
    assert (feedback["query"].to_numpy() != original["query"].to_numpy()).all()
    other = sd.build(val, test, _transform, "mixed", 8)["feedback_train"]
    assert not other["query"].equals(one["feedback_train"]["query"])


def test_uses_the_traffic_replay_transforms():
    if not (ROOT / "scripts" / "simulate_traffic.py").is_file():
        pytest.skip("scripts/simulate_traffic.py (B) not on this branch yet")
    import random
    transform = sd.load_transform()
    assert transform("where is my order", "clean", random.Random(0)) == "where is my order"
    assert len(transform("x" * 600, "verbose", random.Random(0))) == 500
