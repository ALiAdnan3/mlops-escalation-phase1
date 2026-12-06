"""Unit tests for src/reproduce.py comparison logic (no DVC, no git needed)."""
from src.reproduce import compare, flatten

EXPECTED = {"run_name": "a", "threshold": 0.67, "val": {"f1": 0.9675, "recall_R2": 0.9666},
            "test": {"f1": 0.981}}


def test_flatten_nested_keys():
    assert flatten(EXPECTED)["val.f1"] == 0.9675 and "test.f1" in flatten(EXPECTED)


def test_identical_metrics_pass():
    rows, warnings = compare(EXPECTED, EXPECTED, 1e-3)
    assert rows and all(r[4] for r in rows) and not warnings


def test_difference_within_and_beyond_tolerance():
    near = {**EXPECTED, "test": {"f1": 0.9815}}
    far = {**EXPECTED, "test": {"f1": 0.95}}
    assert all(r[4] for r in compare(EXPECTED, near, 1e-3)[0])
    bad = [r for r in compare(EXPECTED, far, 1e-3)[0] if not r[4]]
    assert [r[0] for r in bad] == ["test.f1"]


def test_missing_and_extra_keys_fail():
    missing = {"run_name": "a", "threshold": 0.67, "val": {"f1": 0.9675}, "test": {"f1": 0.981}}
    rows, _ = compare(EXPECTED, missing, 1e-3)
    assert [r[0] for r in rows if not r[4]] == ["val.recall_R2"]
    rows, _ = compare(missing, EXPECTED, 1e-3)
    assert [r[0] for r in rows if not r[4]] == ["val.recall_R2"]


def test_text_difference_is_a_warning_not_a_failure():
    changed = {**EXPECTED, "run_name": "b"}
    rows, warnings = compare(EXPECTED, changed, 1e-3)
    assert all(r[4] for r in rows) and len(warnings) == 1