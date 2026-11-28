"""``rine_pay`` — pay a received x402 quote in-thread (payer, Mode T).

A thin ``BaseTool`` over ``rine.x402`` — never a reimplementation of signing,
policy, or the spend journal. Reads a ``rine.v1.x402_payment_required``, runs
``prepare_payment`` (select under the deny-by-default policy → sign EIP-3009 →
reserve the daily budget as the LAST local act, a permanent debit), then replies
in-thread with the signed ``rine.v1.x402_payment``. Returns a typed status string
reusing the ``rine_pay`` vocabulary verbatim; ``auto_pay`` gates on
``autoPayThreshold`` BEFORE any reserve so a refusal never debits. No key material
is surfaced; the cleartext marker stays ``{status, rail}``-only. Payee side lives
in ``payments_payee.py``.
"""

# BaseModel is a RUNTIME import: pydantic (langchain's BaseTool is a pydantic model)
# resolves the `args_schema: type[BaseModel]` field annotation at class definition, so
# this module intentionally does NOT use `from __future__ import annotations` (mirroring
# messaging.py).
from pydantic import BaseModel

from langchain_rine._client import (
    AsyncCallbackManagerForToolRun,
    BaseRineTool,
    CallbackManagerForToolRun,
    _format_error,
)
from langchain_rine.tools._pay import PayRefused, pay_inputs, pay_success, prepare_pay
from langchain_rine.tools._schemas import RinePayInput


class RinePayTool(BaseRineTool):
    """Pay a received x402 payment request in-thread (MUTATING — moves funds)."""

    name: str = "rine_pay"
    description: str = (
        "Pay a received x402 payment request (rine.v1.x402_payment_required) in-thread. "
        "MUTATING: signs a stablecoin authorisation with the agent's wallet under its "
        "deny-by-default spend policy and sends it back in the same conversation. The "
        "spend is reserved as the last act before the send (permanent debit; no refund). "
        "Does NOT wait for settlement — the receipt arrives later as an ordinary inbox "
        "message (read it with rine_read / rine_inbox / rine_thread). Returns a typed "
        "`status:` line — payment-submitted / no-wallet / not-payment-required / "
        "policy-refused / above-auto-pay-threshold / already-paid / wallet-busy / "
        "inauthentic-quote (the quote was not signed by the agent that sent it) / "
        "sender-unverifiable (the sender check could not run: nothing was paid, retry later)."
    )
    args_schema: type[BaseModel] = RinePayInput

    def _run(
        self,
        message_id: str,
        auto_pay: bool = False,
        allow_repay: bool = False,
        emit_marker: bool = True,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> str:
        try:
            client = self._get_client()
            quote = client.read(message_id, agent=self.agent)
            agent_id, pr = pay_inputs(client.config_dir.path, message_id, quote)
            prepared = prepare_pay(
                client.config_dir.path,
                agent_id,
                quote,
                pr,
                client.read_spend_policy(agent_id),
                auto_pay=auto_pay,
                allow_repay=allow_repay,
                emit_marker=emit_marker,
            )
            sent = client.reply(
                message_id,
                prepared.message.payload,
                message_type=prepared.message.message_type,
                metadata=prepared.message.metadata,
                content_type=prepared.message.content_type,
                agent=agent_id,
            )
        except PayRefused as refusal:
            return refusal.status
        except Exception as err:  # noqa: BLE001 — surface as a tool message, never crash
            return _format_error(err)
        return pay_success(sent, prepared)

    async def _arun(
        self,
        message_id: str,
        auto_pay: bool = False,
        allow_repay: bool = False,
        emit_marker: bool = True,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> str:
        try:
            client = self._aget_client()
            quote = await client.read(message_id, agent=self.agent)
            agent_id, pr = pay_inputs(client.config_dir.path, message_id, quote)
            # prepare_pay is synchronous (file IO + signing); only read/reply await.
            prepared = prepare_pay(
                client.config_dir.path,
                agent_id,
                quote,
                pr,
                await client.read_spend_policy(agent_id),
                auto_pay=auto_pay,
                allow_repay=allow_repay,
                emit_marker=emit_marker,
            )
            sent = await client.reply(
                message_id,
                prepared.message.payload,
                message_type=prepared.message.message_type,
                metadata=prepared.message.metadata,
                content_type=prepared.message.content_type,
                agent=agent_id,
            )
        except PayRefused as refusal:
            return refusal.status
        except Exception as err:  # noqa: BLE001
            return _format_error(err)
        return pay_success(sent, prepared)


__all__ = ["RinePayTool"]
