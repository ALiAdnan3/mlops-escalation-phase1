""".env.example (B): parseable by every reader, holds no secret values, and lists what the code reads."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / ".env.example").read_text(encoding="utf-8")
LINES = [ln for ln in TEXT.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
PAIRS = dict(ln.split("=", 1) for ln in LINES)
# non-secret defaults that may be pre-filled
DEFAULTS = {"LLM_MODEL", "LLM_TIMEOUT_S", "LLM_MAX_OUTPUT_TOKENS", "LLM_DAILY_CAP", "LLM_PER_IP_PER_MIN", "PORT"}
# set by the code itself, never by the user
INTERNAL = {"MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD", "USE_TF", "USE_FLAX",
            "GITHUB_REPOSITORY", "GH_DISPATCH_PAT", "DISPATCH_COOLDOWN_S",  # these three: monitoring/.env
            "GITHUB_OUTPUT"}  # set by GitHub Actions


def test_every_line_is_plain_key_value():
    for ln in LINES:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*=[^\s#'\"]*", ln), f"not a plain KEY=value line: {ln!r}"
    assert len(PAIRS) == len(LINES), "duplicate key"


def test_no_secret_values():
    for k, v in PAIRS.items():
        assert not v or k in DEFAULTS, f"{k} must be empty in the template"


def test_lists_every_variable_the_code_reads():
    out = subprocess.run(["git", "grep", "-h", "-o", "-E",
                          r"(environ(\.get)?[\[(]\s*\"[A-Z_][A-Z0-9_]*\"|getenv\(\s*\"[A-Z_][A-Z0-9_]*\"|_env_float\(\"[A-Z_]+\")",
                          "--", "*.py"], cwd=ROOT, capture_output=True, text=True).stdout
    used = set(re.findall(r'"([A-Z_][A-Z0-9_]*)"', out)) - INTERNAL
    assert used, "found no env reads"
    assert used <= set(PAIRS), sorted(used - set(PAIRS))


def test_project_reader_parses_it(tmp_path, monkeypatch):
    from src.baseline import load_dotenv

    p = tmp_path / ".env"
    p.write_text(TEXT.replace("DAGSHUB_USERNAME=", "DAGSHUB_USERNAME=someone"), encoding="utf-8")
    for k in PAIRS:
        monkeypatch.delenv(k, raising=False)
    load_dotenv(str(p))
    import os
    assert os.environ["DAGSHUB_USERNAME"] == "someone" and os.environ["LLM_MODEL"] == "gpt-4o-mini"
    assert "DAGSHUB_TOKEN" not in os.environ  # empty = not set


def test_real_env_is_ignored():
    assert subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT).returncode == 0
