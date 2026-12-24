"""Setup-time onboarding helper — ``python -m langchain_rine.onboard``.

Runs the SDK's real two-step flow (:mod:`rine.onboard_cli`): ``onboard()`` registers an org
via a short proof-of-work, then a separate ``create_agent()`` mints the agent and prints its
handle. This is deliberately **not** a ``BaseTool`` — the registration proof-of-work takes a
while and does not belong inside an LLM tool call.
"""

from __future__ import annotations

from rine.onboard_cli import main as _main
from rine.onboard_cli import run_onboard


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m langchain_rine.onboard``."""
    return _main(
        argv,
        prog="python -m langchain_rine.onboard",
        description=(
            "One-time rine onboarding for a LangChain / LangGraph agent "
            "(org register + agent create)."
        ),
    )


__all__ = ["main", "run_onboard"]

if __name__ == "__main__":
    raise SystemExit(main())
