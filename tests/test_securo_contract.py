"""The manifest checked by Securo's own validator, and the plugin started as the runner starts it.

Needs a Securo backend checkout: SECURO_BACKEND=/path/to/securo/backend
(and its dependencies installed, for the manifest). Skipped otherwise.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

from conftest import ROOT

BACKEND = os.environ.get("SECURO_BACKEND")
pytestmark = pytest.mark.skipif(not BACKEND, reason="set SECURO_BACKEND to a Securo backend checkout")


@pytest.fixture(scope="module")
def manifest():
    # Importing Securo's settings needs these; the same synthetic values its own tests use.
    os.environ.setdefault("SECRET_KEY", "synthetic-test-signing-key-not-for-production")
    os.environ.setdefault("CREDENTIALS_DIRECTORY", "")
    sys.path.insert(0, str(pathlib.Path(BACKEND)))
    from app.plugins import manifest as module

    return module.parse_manifest(json.loads((ROOT / "securo-plugin.json").read_text()))


def test_manifest_is_valid(manifest):
    assert manifest.id == "augustaklug/securo-ai-categorizer"
    assert {s.scope for s in manifest.api_scopes} == {"transactions:write", "categories:read"}


def test_every_integration_only_runs_the_routine(manifest):
    for integration in manifest.contributes.integrations:
        # No sync and no records: Securo never calls `sync`, only `routine`.
        assert not integration.syncs and not integration.is_provider
        assert [(r.key, r.every_minutes, r.timeout_seconds) for r in integration.routines] == [("categorize", 60, 600)]
        assert [f.key for f in integration.fields if f.required] == ["api_key", "model"]
        assert [f.key for f in integration.fields if f.secret] == ["api_key"]


def _host(request: dict) -> dict:
    """One call, exactly as the runner makes it: `python -I -S host.py <root> <entrypoint>`, standard library only."""
    entrypoint = json.loads((ROOT / "securo-plugin.json").read_text())["runtime"]["entrypoint"]
    done = subprocess.run(
        [sys.executable, "-I", "-S", str(pathlib.Path(BACKEND) / "plugin_runner" / "host.py"), str(ROOT), entrypoint],
        input=json.dumps(request).encode(), capture_output=True, timeout=60, env={"PATH": os.environ["PATH"]},
    )
    return json.loads(done.stdout)


def test_the_runner_can_load_and_call_the_plugin():
    reply = _host({"method": "routine", "params": {"routine": "categorize", "state": {}},
                   "secrets": {}, "config": {}, "securo": {"integration": "openrouter"}})
    assert reply == {"ok": False, "error": {"type": "NeedsAuth", "message": "fill in the OpenRouter API key"}}
    assert not _host({"method": "sync", "params": {}})["ok"]  # there is no sync to call
