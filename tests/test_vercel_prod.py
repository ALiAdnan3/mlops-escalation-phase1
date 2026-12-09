"""scripts/vercel_prod.py (B): production alias lookup, wait, and restore against a fake Vercel API."""
from __future__ import annotations

import io
import json
import subprocess
import urllib.error
import urllib.parse

import pytest

from scripts import vercel_prod as vp

TOKEN = "tok-secret-123"
HOST = "escalation-service-five.vercel.app"
OLD = {"id": "dpl_old", "url": "escalation-service-old.vercel.app"}
NEW = {"id": "dpl_new", "url": "escalation-service-new.vercel.app"}


class FakeVercel:
    """Minimal fake of the endpoints vercel_prod uses. `alias` is the deployment the host points to."""

    def __init__(self, alias="dpl_old", promote_ok=True, alias_ok=True, alias_moves_after=0, deny=False):
        self.alias, self.promote_ok, self.alias_ok, self.deny = alias, promote_ok, alias_ok, deny
        self.alias_moves_after, self.pending = alias_moves_after, None
        self.calls: list[tuple[str, str, dict, dict | None]] = []

    def __call__(self, req, timeout=None):
        u = urllib.parse.urlparse(req.full_url)
        q = dict(urllib.parse.parse_qsl(u.query))
        body = json.loads(req.data) if req.data else None
        self.calls.append((req.get_method(), u.path, q, body))
        assert req.get_header("Authorization") == f"Bearer {TOKEN}"
        if self.deny:
            return self._error(404, {"error": {"code": "not_found", "message": "User not found."}})
        m, p = req.get_method(), u.path
        if self.pending and m == "GET" and p.startswith("/v4/aliases/"):
            self.alias_moves_after -= 1
            if self.alias_moves_after < 0:
                self.alias, self.pending = self.pending, None
        if m == "GET" and p == f"/v4/aliases/{HOST}":
            return self._ok({"alias": HOST, "deploymentId": self.alias, "uid": "al_1"})
        if m == "GET" and p.startswith("/v13/deployments/"):
            key = p.rsplit("/", 1)[1]
            for d in (OLD, NEW):
                if key in (d["id"], d["url"]):
                    return self._ok({"id": d["id"], "url": d["url"]})
            return self._error(404, {"error": {"code": "not_found", "message": "Deployment not found"}})
        if m == "GET" and p == "/v6/deployments":
            return self._ok({"deployments": [{"uid": NEW["id"], "url": NEW["url"]}]})
        if m == "POST" and p.startswith("/v10/projects/prj_1/promote/"):
            if not self.promote_ok:
                return self._error(402, {"error": {"code": "payment_required", "message": "Upgrade to Pro"}})
            self.pending = p.rsplit("/", 1)[1]
            return self._ok({})
        if m == "POST" and p.startswith("/v2/deployments/") and p.endswith("/aliases"):
            if not self.alias_ok:
                return self._error(403, {"error": {"code": "forbidden", "message": "no"}})
            self.alias = p.split("/")[3]
            return self._ok({"alias": body["alias"]})
        raise AssertionError(f"unexpected call {m} {p}")

    @staticmethod
    def _ok(obj):
        return io.BytesIO(json.dumps(obj).encode())

    @staticmethod
    def _error(code, obj):
        raise urllib.error.HTTPError("https://api.vercel.com", code, "err", {}, io.BytesIO(json.dumps(obj).encode()))


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("VERCEL_TOKEN", TOKEN)
    monkeypatch.setenv("VERCEL_PROJECT_ID", "prj_1")
    monkeypatch.setenv("VERCEL_ORG_ID", "team_abc")
    monkeypatch.delenv("APP_URL", raising=False)
    out = tmp_path / "gh_out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    return out


def _no_cli(*a, **k):
    raise AssertionError("the CLI must not be called")


def test_host_of():
    assert vp.host_of("https://A.vercel.app/health") == "a.vercel.app"
    assert vp.host_of("a.vercel.app") == "a.vercel.app"


def test_team_id_only_for_team_orgs():
    fake = FakeVercel()
    vp.Vercel(TOKEN, "prj_1", "team_abc", opener=fake).alias_target(HOST)
    vp.Vercel(TOKEN, "prj_1", "user123", opener=fake).alias_target(HOST)
    assert fake.calls[0][2]["teamId"] == "team_abc" and "teamId" not in fake.calls[1][2]
    assert fake.calls[0][2]["projectId"] == "prj_1"


def test_current_follows_the_alias_and_writes_outputs(env, capsys):
    fake = FakeVercel(alias="dpl_old")
    assert vp.main(["current", "--host", f"https://{HOST}", "--github-output"], opener=fake) == 0
    assert env.read_text() == f"id=dpl_old\nurl=https://{OLD['url']}\n"
    out = capsys.readouterr().out
    assert "dpl_old" in out and TOKEN not in out


def test_current_without_host_uses_latest_production(capsys):
    assert vp.main(["current"], opener=FakeVercel()) == 0
    assert "dpl_new" in capsys.readouterr().out


def test_api_error_is_exit_2_and_never_prints_the_token(capsys):
    assert vp.main(["current", "--host", HOST], opener=FakeVercel(deny=True)) == 2
    out = capsys.readouterr().out
    assert "HTTP 404" in out and "User not found" in out and TOKEN not in out


def test_missing_token_is_exit_2(monkeypatch):
    monkeypatch.delenv("VERCEL_TOKEN")
    assert vp.main(["current"], opener=FakeVercel()) == 2


def test_wait_alias_until_it_moves():
    fake = FakeVercel(alias="dpl_old")
    fake.pending, fake.alias_moves_after = "dpl_new", 2           # moves on the 3rd lookup
    sleeps = []
    rc = vp.main(["wait-alias", "--host", HOST, "--deployment", f"https://{NEW['url']}", "--every", "1"],
                 opener=fake, sleep=sleeps.append)
    assert rc == 0 and len(sleeps) == 2


def test_wait_alias_times_out(capsys):
    fake = FakeVercel(alias="dpl_old")
    rc = vp.main(["wait-alias", "--host", HOST, "--deployment", NEW["url"], "--timeout", "0"],
                 opener=fake, sleep=lambda s: None)
    assert rc == 1 and "still does not point to dpl_new" in capsys.readouterr().out


def test_restore_by_rest_promote():
    fake = FakeVercel(alias="dpl_new")
    assert vp.main(["restore", "--host", HOST, "--to", "dpl_old"], opener=fake, run=_no_cli,
                   sleep=lambda s: None) == 0
    assert fake.alias == "dpl_old"
    assert ("POST", "/v10/projects/prj_1/promote/dpl_old", {"teamId": "team_abc"}, None) in fake.calls


def test_restore_falls_back_to_cli_then_alias(capsys):
    fake = FakeVercel(alias="dpl_new", promote_ok=False)
    cli_calls = []

    def cli(cmd, **kw):
        cli_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", f"Error: User not found. (404) token {TOKEN}")

    assert vp.main(["restore", "--host", HOST, "--to", "dpl_old", "--url", f"https://{OLD['url']}",
                    "--verify-timeout", "0"], opener=fake, run=cli, sleep=lambda s: None) == 0
    assert fake.alias == "dpl_old"
    assert cli_calls[0][:3] == ["vercel", "rollback", f"https://{OLD['url']}"] and "--scope=team_abc" in cli_calls[0]
    out = capsys.readouterr().out
    assert "rest-promote: failed" in out and "cli-rollback: failed" in out and "via rest-alias" in out
    assert TOKEN not in out


def test_restore_reports_manual_steps_when_everything_fails(capsys):
    fake = FakeVercel(alias="dpl_new", promote_ok=False, alias_ok=False)

    def cli(cmd, **kw):
        raise FileNotFoundError("vercel")

    assert vp.main(["restore", "--host", HOST, "--to", "dpl_old", "--verify-timeout", "0"], opener=fake, run=cli,
                   sleep=lambda s: None) == 1
    out = capsys.readouterr().out
    assert "::error::Automatic rollback failed" in out and "Instant Rollback" in out


def test_cd_waits_for_the_alias_and_restores_through_the_helper():
    from pathlib import Path

    import yaml
    root = Path(__file__).resolve().parents[1]
    steps = yaml.safe_load((root / ".github/workflows/cd.yml").read_text(encoding="utf-8"))["jobs"]["deploy"]["steps"]
    names = [s.get("name", "") for s in steps]
    runs = {s.get("name", ""): s.get("run", "") for s in steps}
    i_prev = next(i for i, n in enumerate(names) if "rollback target" in n)
    i_deploy = next(i for i, n in enumerate(names) if n.startswith("vercel build + deploy"))
    i_wait = next(i for i, n in enumerate(names) if n.startswith("Wait until the production URL"))
    i_smoke = next(i for i, n in enumerate(names) if n.startswith("Smoke test"))
    assert i_prev < i_deploy < i_wait < i_smoke
    rb = next(s for s in steps if s.get("name", "").startswith("Roll back"))
    assert "vercel_prod.py restore" in rb["run"] and "vercel rollback" not in rb["run"]
    assert "|| echo" in runs[names[i_prev]]            # recording the target never blocks a deploy
