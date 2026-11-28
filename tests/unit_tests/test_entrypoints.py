"""``python -m langchain_rine.onboard`` run the way an operator runs it, with only HTTP mocked.

``--help`` goes through ``runpy`` as ``__main__`` (what ``python -m`` does), so a module that
lost its ``__main__`` guard prints nothing and fails here. The default lane then runs to
completion with the real SDK: it must exit 0 and print the agent it created. Before this file
no test called ``main``.

scripts/check-entrypoint-smoke.py derives the entry points from source and requires each to be
declared below (or exempted there).

# entrypoint-smoke: py:langchain_rine.onboard
"""

from __future__ import annotations

import json
import os
import runpy
import sys

import httpx
import pytest
import respx
from rine._crypto.derive_nodes import derive_org
from rine._owner import load_root

from langchain_rine import onboard

from ..conftest import API_URL, mock_token

MODULE = "langchain_rine.onboard"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No ambient identity or owner directory; the API is the mocked one."""
    monkeypatch.setenv("RINE_CONFIG_DIR", str(tmp_path / "rine"))
    monkeypatch.setenv("RINE_OWNER_DIR", str(tmp_path / "owner"))
    monkeypatch.setenv("RINE_API_URL", API_URL)
    (tmp_path / "rine").mkdir()


def test_help_when_run_as_a_module_then_prints_usage_and_exits_zero(monkeypatch, capsys):
    """``python -m`` with ``--help`` prints the usage and exits 0."""
    monkeypatch.setattr(sys, "argv", [MODULE, "--help"])
    monkeypatch.delitem(sys.modules, MODULE)  # runpy would warn about a module already imported

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module(MODULE, run_name="__main__")

    captured = capsys.readouterr()
    assert exit_info.value.code == 0
    assert f"usage: python -m {MODULE}" in captured.out
    assert "Traceback" not in captured.err


@respx.mock
def test_onboard_when_run_with_its_required_flags_then_registers_an_org_and_an_agent(
    monkeypatch, tmp_path, capsys
):
    """The default lane registers an org, creates the agent, and exits 0."""
    # Only the proof-of-work solve is replaced: it is CPU time, not a boundary.
    monkeypatch.setattr("rine._onboard.solve_timelock", lambda *args, **kwargs: "nonce")
    respx.post(f"{API_URL}/auth/register").mock(
        return_value=httpx.Response(
            200,
            json={
                "challenge_id": "c1",
                "algorithm": "rsa-timelock-v1",
                "prefix": "p",
                "modulus": "7",
                "difficulty": 1,
            },
        )
    )
    respx.post(f"{API_URL}/auth/register/solve").mock(side_effect=_serve_solve)
    mock_token()
    respx.post(f"{API_URL}/agents").mock(side_effect=_echo_created_agent)
    respx.post(url__regex=rf"{API_URL}/agents/[0-9a-f-]{{36}}/mls/key-packages").mock(
        return_value=httpx.Response(201, json={"stored": 16})
    )

    code = onboard.main(
        [
            "--email=ops@acme.test",
            "--org-slug=acme",
            "--org-name=Acme",
            "--agent-name=scout",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "scout@myorg.rine.network" in captured.out
    assert "Traceback" not in captured.err
    assert (tmp_path / "rine" / "profiles.json").is_file()


def _serve_solve(request: httpx.Request) -> httpx.Response:
    """Answer the solve with the org id the client committed to, as an accepting server does."""
    root = load_root(os.environ["RINE_OWNER_DIR"])
    assert root is not None
    return httpx.Response(200, json={"org_id": derive_org(root).org_id})


def _echo_created_agent(request: httpx.Request) -> httpx.Response:
    """A ``POST /agents`` answer naming the id and name the client chose, as the server does."""
    body = json.loads(request.content)
    return httpx.Response(
        201,
        json={
            "id": body["id"],
            "name": body["name"],
            "handle": f"{body['name']}@myorg.rine.network",
            "human_oversight": body["human_oversight"],
            "incoming_policy": "accept_all",
            "outgoing_policy": "send_all",
            "created_at": "2024-01-01T00:00:00Z",
        },
    )
