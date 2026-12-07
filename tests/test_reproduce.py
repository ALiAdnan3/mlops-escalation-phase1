"""Unit tests for src/reproduce.py comparison logic (no DVC, no git needed)."""
from src.reproduce import IGNORE_KEYS, compare, flatten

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

def test_threshold_run_id_data_version_are_ignored():
    actual = {**EXPECTED, "threshold": 0.29, "run_id": "x", "data_version": "y"}
    expected = {**EXPECTED, "run_id": "a", "data_version": "b"}
    rows, warnings = compare(expected, actual, 1e-2)
    assert all(r[4] for r in rows) and not warnings
    assert not any(r[0] in IGNORE_KEYS for r in rows)


def test_ignore_matches_nested_leaf_names_only():
    e = {"val": {"threshold": 0.1, "f1": 0.9}}
    a = {"val": {"threshold": 0.9, "f1": 0.5}}
    assert [r[0] for r in compare(e, a, 1e-2)[0] if not r[4]] == ["val.f1"]
    assert not [r for r in compare(e, a, 1e-2, ignore=())[0] if r[0] == "val.threshold" and r[4]]


def test_default_tolerance_is_1e_2():
    from src.reproduce import main
    import inspect
    assert inspect.getsource(main).count("default=1e-2") == 1
