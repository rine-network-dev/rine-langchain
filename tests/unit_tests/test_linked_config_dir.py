"""A bound project ``.rine`` link: files come from its store entry, the link is what is shown.

A tool keeps the clients it built, sync and async, and each keeps the store entry the walk
accepted, so a link re-pointed between two calls is not followed by the payer. Onboarding
prints the link, the path the user made, not the store entry behind it.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import respx
from rine import onboard_report
from rine._crypto.keys import save_agent_keys
from rine.testing import WORLD, linked_project, repoint_link, write_agent_identity

from langchain_rine import RinePayTool
from langchain_rine import onboard as onboard_module

from ..conftest import (
    AGENT_ID,
    API_URL,
    MESSAGE_ID,
    OTHER_AGENT_ID,
    mock_agents,
    mock_recipient_keys,
    mock_token,
)
from .test_payment_tools import _install_wallet, _mock_quote, _mock_reply


@pytest.fixture
def project(tmp_path, monkeypatch) -> tuple[Path, str]:
    """A bound link under a private HOME, with the cwd inside its project."""
    home = Path(os.path.realpath(tmp_path)) / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("RINE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    link, store = linked_project(home)
    monkeypatch.chdir(link.parent)
    return link, store


def _quote_in(store: str) -> None:
    """A readable quote, a wallet and a spend policy in ``store``, and the reply mocked."""
    write_agent_identity(store, AGENT_ID)
    save_agent_keys(store, OTHER_AGENT_ID, WORLD.keys(OTHER_AGENT_ID))
    _install_wallet(store)
    mock_token()
    mock_agents()
    mock_recipient_keys()
    _mock_quote(store)
    _mock_reply()


@respx.mock
def test_pay_when_the_link_is_repointed_between_calls_then_the_wallet_is_read_from_the_entry(
    project,
):
    """The tool's client pays from the entry it accepted, not the one the link names now."""
    link, store = project
    _quote_in(store)
    tool = RinePayTool(api_url=API_URL)
    tool._get_client()
    repoint_link(link)

    out = tool.invoke({"message_id": MESSAGE_ID})

    assert "status: payment-submitted" in out


@respx.mock
async def test_apay_when_the_link_is_repointed_between_calls_then_the_wallet_is_read_from_the_entry(  # noqa: E501
    project,
):
    """The async arm pays from the entry its client accepted, as the sync arm does."""
    link, store = project
    _quote_in(store)
    tool = RinePayTool(api_url=API_URL)
    tool._aget_client()
    repoint_link(link)

    out = await tool.ainvoke({"message_id": MESSAGE_ID})

    assert "status: payment-submitted" in out


def test_onboard_when_in_a_bound_project_then_files_go_to_the_entry_and_the_link_is_shown(
    project, monkeypatch, capsys
):
    """Onboarding writes into the store entry and prints the link as the config directory."""
    link, store = project
    written: list[str] = []

    def fake_onboard(*, config_dir: str, **_: object) -> object:
        written.append(config_dir)
        return type("Registration", (), {"org_words": "w", "phrase_path": "p"})()

    class FakeClient:
        def __init__(self, *, config_dir: str, api_url: str) -> None:
            written.append(config_dir)
            agent = type("Agent", (), {"handle": "a@o", "id": AGENT_ID})()
            agent.verification_words = "v"
            self.admin = type("Admin", (), {"create_agent": lambda _self, _name: agent})()

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(onboard_module, "onboard", fake_onboard)
    monkeypatch.setattr(onboard_module, "SyncRineClient", FakeClient)
    monkeypatch.setattr(
        onboard_report,
        "compare_verification_words_for_agent",
        lambda config_dir, *_: written.append(config_dir),
    )
    monkeypatch.setattr(onboard_report, "verification_words_lines", lambda *_, **__: [])

    onboard_module.run_onboard(
        email="e@x", org_slug="o", org_name="O", agent_name="a", api_url=API_URL
    )

    assert written == [store, store, store]
    assert f"Config directory: {link}\n" in capsys.readouterr().out
