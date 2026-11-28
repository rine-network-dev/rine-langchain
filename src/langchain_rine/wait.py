"""The interrupt a graph raises to wait for a rine reply, and the check that recognises it.

``RineThreadResumer`` wakes a parked thread only when its pending interrupt is one of these.
A thread bound to a conversation can re-arm at an interrupt that has nothing to do with the
peer, such as a human-approval ``HumanInterrupt``; a peer's follow-up message must not answer
that question. A graph raises the wait with ``interrupt(make_rine_wait_interrupt(to, question))``.

Side-effect-free at import: no network, no client, no langgraph.
"""

from __future__ import annotations

from typing import Any, Final

#: The ``action_request.action`` that marks an interrupt as a wait for a rine reply.
RINE_WAIT_ACTION: Final = "rine_wait_reply"

__all__ = ["RINE_WAIT_ACTION", "is_rine_wait_interrupt", "make_rine_wait_interrupt"]


def make_rine_wait_interrupt(to: str, question: str) -> dict[str, Any]:
    """Build the Agent-Inbox ``HumanInterrupt`` value that parks a graph awaiting a rine reply."""
    return {
        "action_request": {
            "action": RINE_WAIT_ACTION,
            "args": {"to": to, "question": question},
        },
        "config": {
            "allow_ignore": True,
            "allow_respond": True,
            "allow_edit": False,
            "allow_accept": False,
        },
        "description": f"Awaiting a rine reply from {to}",
    }


def is_rine_wait_interrupt(value: Any) -> bool:
    """True iff ``value`` is an interrupt value raised by :func:`make_rine_wait_interrupt`."""
    if not isinstance(value, dict):
        return False
    request = value.get("action_request")
    return isinstance(request, dict) and request.get("action") == RINE_WAIT_ACTION
