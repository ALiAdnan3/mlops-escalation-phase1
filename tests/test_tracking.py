"""Tracking helper: where runs go, and that data_version is stable."""
import pytest

from src.common import tracking

ENV_KEYS = ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD",
            "DAGSHUB_USERNAME", "DAGSHUB_TOKEN", "DAGSHUB_USER_TOKEN"]
DAGSHUB = "https://dagshub.com/owner/repo.mlflow"


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    # run from an empty dir so the repo's real .env is not picked up
    monkeypatch.chdir(tmp_path)
    for k in ENV_KEYS:
        # setenv first so monkeypatch records the original state and restores it after the test,
        # even for keys that resolve_tracking_uri() sets itself
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    return monkeypatch


def test_no_credentials_falls_back_to_local_sqlite(clean_env):
    assert tracking.resolve_tracking_uri(DAGSHUB) == tracking.LOCAL_TRACKING_URI


@pytest.mark.parametrize("token_var", ["DAGSHUB_TOKEN", "DAGSHUB_USER_TOKEN"])
def test_dagshub_credentials_select_dagshub(clean_env, token_var):
    clean_env.setenv("DAGSHUB_USERNAME", "someone")
    clean_env.setenv(token_var, "secret")
    assert tracking.resolve_tracking_uri(DAGSHUB) == DAGSHUB
    import os
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "secret"


def test_explicit_uri_wins_over_credentials(clean_env):
    clean_env.setenv("DAGSHUB_USERNAME", "someone")
    clean_env.setenv("DAGSHUB_TOKEN", "secret")
    clean_env.setenv("MLFLOW_TRACKING_URI", "sqlite:///other.db")
    assert tracking.resolve_tracking_uri(DAGSHUB) == "sqlite:///other.db"


def test_dotenv_is_read_but_never_overrides(clean_env, tmp_path):
    (tmp_path / ".env").write_text("DAGSHUB_USERNAME=fromfile\nDAGSHUB_TOKEN='tok'\n# comment\n")
    clean_env.setenv("DAGSHUB_USERNAME", "fromenv")
    tracking.load_dotenv()
    import os
    assert os.environ["DAGSHUB_USERNAME"] == "fromenv"
    assert os.environ["DAGSHUB_TOKEN"] == "tok"


def test_data_version_depends_on_content_not_order(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    a.write_bytes(b"one"), b.write_bytes(b"two")
    v1 = tracking.data_version([a, b])
    assert v1 == tracking.data_version([b, a])
    b.write_bytes(b"changed")
    assert tracking.data_version([a, b]) != v1


def test_flatten_nests_and_truncates():
    out = tracking.flatten({"a": {"b": 1}, "c": "x" * 600})
    assert out["a.b"] == "1" and len(out["c"]) == 500
