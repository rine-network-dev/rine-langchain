"""``python -m langchain_rine.onboard`` prints the report every integration shares."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from rine import onboard_report
from rine._config_dir import resolve_config_dir
from rine._crypto.keys import save_agent_keys
from rine.testing import WORLD
from rine.types import AgentRead, RegistrationResult
from rine.verification_words import verification_words_for_key

from langchain_rine import onboard as onboard_module

from ..conftest import AGENT_ID, API_URL

REGISTRATION = RegistrationResult(
    org_id="org-1", org_words="one two three", phrase_path="/owner/recovery-phrase.txt"
)


def test_run_onboard_when_it_succeeds_then_prints_the_shared_report(
    tmp_path, monkeypatch, capsys
) -> None:
    """The script prints the registering line, the org report, then the agent report."""
    runtime = str(tmp_path / "runtime")
    keys = WORLD.keys(AGENT_ID)
    words = verification_words_for_key(keys.signing.public_key)
    agent = AgentRead(
        id=UUID(AGENT_ID),
        name="scout",
        handle="scout@acme.rine.network",
        created_at=datetime.now(UTC),
        verification_words=words,
    )

    class FakeClient:
        def __init__(self, *, config_dir: str, api_url: str) -> None:
            save_agent_keys(config_dir, AGENT_ID, keys)
            self.admin = type("Admin", (), {"create_agent": lambda _self, _name: agent})()

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(onboard_module, "onboard", lambda **_: REGISTRATION)
    monkeypatch.setattr(onboard_module, "SyncRineClient", FakeClient)

    onboard_module.run_onboard(
        email="a@acme.test",
        org_slug="acme",
        org_name="Acme",
        agent_name="scout",
        api_url=API_URL,
        config_dir=runtime,
    )

    expected = [
        onboard_report.registering("Acme", "acme", API_URL),
        *onboard_report.registered_lines(REGISTRATION),
        *onboard_report.agent_lines(agent, resolve_config_dir(runtime)),
    ]
    assert capsys.readouterr().out.splitlines() == expected
