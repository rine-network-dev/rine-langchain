"""The resumer wakes a thread only from the wait interrupt rine's own pattern raises.

A thread bound to ``(handle, conversation_id)`` can re-arm at a later interrupt that has
nothing to do with the peer: a human-approval ``HumanInterrupt``. A follow-up message in the
same conversation must not answer that question. Driven through the public resumer against a
real graph and a real ``InMemorySaver``; messages are real ``DecryptedMessage`` objects.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from langchain_rine._threadmap import InMemoryThreadMap
from langchain_rine.inbound import ResumeStatus, RineThreadResumer
from langchain_rine.wait import RINE_WAIT_ACTION, is_rine_wait_interrupt, make_rine_wait_interrupt

from ..conftest import MESSAGE_ID
from .test_inbound import CONVERSATION_ID, SECOND_MESSAGE_ID, SENDER, THREAD, _message, _State

CONFIG = {"configurable": {"thread_id": THREAD}}

APPROVAL_REQUEST = {
    "action_request": {"action": "delete_production_database", "args": {}},
    "config": {
        "allow_ignore": True,
        "allow_respond": True,
        "allow_edit": False,
        "allow_accept": True,
    },
    "description": "A human must approve this action",
}


def _approve(state: _State) -> dict[str, Any]:
    response = interrupt(APPROVAL_REQUEST)
    return {"reply": str(response)}


def _wait_for_peer(state: _State) -> dict[str, Any]:
    response = interrupt(make_rine_wait_interrupt(SENDER, "ready?"))
    return {"reply": str(response["args"]["text"])}


def _graph(saver: InMemorySaver, *, wait_first: bool) -> Any:
    """A graph that parks at a human approval, optionally after waiting for the peer first."""
    builder: StateGraph = StateGraph(_State)
    builder.add_node("approve", _approve)
    if wait_first:
        builder.add_node("wait", _wait_for_peer)
        builder.add_edge(START, "wait")
        builder.add_edge("wait", "approve")
    else:
        builder.add_edge(START, "approve")
    builder.add_edge("approve", END)
    return builder.compile(checkpointer=saver)


def _parked(*, wait_first: bool) -> tuple[Any, InMemoryThreadMap, RineThreadResumer]:
    graph = _graph(InMemorySaver(), wait_first=wait_first)
    store = InMemoryThreadMap()
    resumer = RineThreadResumer(graph, store)
    resumer.register(SENDER, CONVERSATION_ID, THREAD)
    graph.invoke({"reply": ""}, CONFIG)
    return graph, store, resumer


class TestApprovalInterruptIsNotAnswerable:
    def test_handle_inbound_when_thread_waits_on_human_approval_skips_and_leaves_it_new(
        self, caplog
    ):
        graph, store, resumer = _parked(wait_first=False)

        with caplog.at_level(logging.WARNING, logger="langchain_rine.inbound"):
            result = resumer.handle_inbound(_message(plaintext="approved, go ahead"))

        assert result.status is ResumeStatus.SKIPPED_NOT_RINE_INTERRUPT
        assert result.thread_id == THREAD
        assert not result.should_ack
        assert graph.get_state(CONFIG).next == ("approve",)
        assert not store.is_consumed(SENDER, CONVERSATION_ID, MESSAGE_ID)
        assert "interrupt rine did not raise" in caplog.text

    async def test_ahandle_inbound_when_thread_waits_on_human_approval_skips(self):
        graph, _, resumer = _parked(wait_first=False)

        result = await resumer.ahandle_inbound(_message(plaintext="approved"))

        assert result.status is ResumeStatus.SKIPPED_NOT_RINE_INTERRUPT
        assert graph.get_state(CONFIG).next == ("approve",)

    def test_expire_when_thread_waits_on_human_approval_skips(self):
        graph, store, resumer = _parked(wait_first=False)

        result = resumer.expire(SENDER, CONVERSATION_ID)

        assert result.status is ResumeStatus.SKIPPED_NOT_RINE_INTERRUPT
        assert graph.get_state(CONFIG).next == ("approve",)
        assert store.get(SENDER, CONVERSATION_ID) == THREAD

    def test_handle_inbound_after_the_peer_reply_does_not_answer_the_next_approval(self):
        """The peer's reply wakes the wait; its follow-up must not answer the approval after it."""
        graph, store, resumer = _parked(wait_first=True)

        first = resumer.handle_inbound(_message(plaintext="yes, ready"))
        assert first.status is ResumeStatus.RESUMED
        assert graph.get_state(CONFIG).values["reply"] == "yes, ready"

        follow_up = resumer.handle_inbound(
            _message(plaintext="approved", msg_id=SECOND_MESSAGE_ID)
        )

        assert follow_up.status is ResumeStatus.SKIPPED_NOT_RINE_INTERRUPT
        assert graph.get_state(CONFIG).next == ("approve",)
        assert store.get(SENDER, CONVERSATION_ID) == THREAD


class TestRineWaitInterruptStillResumes:
    def test_handle_inbound_when_thread_waits_on_a_rine_wait_resumes(self):
        graph, _, resumer = _parked(wait_first=True)

        result = resumer.handle_inbound(_message(plaintext="go"))

        assert result.status is ResumeStatus.RESUMED
        assert graph.get_state(CONFIG).values["reply"] == "go"

    def test_make_rine_wait_interrupt_is_recognised_and_other_values_are_not(self):
        assert is_rine_wait_interrupt(make_rine_wait_interrupt(SENDER, "q"))
        assert (
            make_rine_wait_interrupt(SENDER, "q")["action_request"]["action"] == RINE_WAIT_ACTION
        )
        assert not is_rine_wait_interrupt(APPROVAL_REQUEST)
        assert not is_rine_wait_interrupt({"prompt": "awaiting reply"})
        assert not is_rine_wait_interrupt("rine_wait_reply")
        assert not is_rine_wait_interrupt({"action_request": "rine_wait_reply"})
