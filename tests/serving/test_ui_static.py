"""public/ UI: static checks that need no browser. Owner: B.

A full browser check (Playwright + Edge against the stub server) was run by hand; see the PR.
"""
import re
from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[2] / "public"
HTML = (PUBLIC / "index.html").read_text(encoding="utf-8")
JS = (PUBLIC / "app.js").read_text(encoding="utf-8")
CSS = (PUBLIC / "styles.css").read_text(encoding="utf-8")


def test_every_id_used_in_js_exists_in_html():
    used = set(re.findall(r'\$\("([\w-]+)"\)', JS))
    defined = set(re.findall(r'\bid="([\w-]+)"', HTML))
    assert used and used <= defined, used - defined


def test_assets_are_local_only():
    for src in re.findall(r'(?:src|href)="([^"]+)"', HTML):
        assert not src.startswith(("http:", "https:", "//")), src
    assert "@import" not in CSS and "url(http" not in CSS


def test_text_is_never_injected_as_html():
    assert "innerHTML" not in JS and "insertAdjacentHTML" not in JS and "document.write" not in JS


def test_calls_only_contract_routes():
    routes = set(re.findall(r'call\("(/[\w]+)"', JS))
    assert routes == {"/health", "/reply", "/explain", "/feedback"}


def test_openai_notice_and_synthetic_data_notice():
    assert "OpenAI" in HTML and "synthetic" in HTML


def test_dark_mode_and_mobile_viewport():
    assert "prefers-color-scheme: dark" in CSS
    assert 'name="viewport"' in HTML
