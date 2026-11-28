"""The steps of ``rine_pay`` that need no client: read the quote, gate, prepare, render.

Every refusal raises :class:`PayRefused` carrying the typed ``status:`` line the tool returns,
so the sync and async tool bodies keep only their ``read`` and ``reply`` awaits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rine._constants import MessageType
from rine.x402 import (
    PolicyRead,
    PreparedPayment,
    X402Error,
    X402ErrorCode,
    is_auto_payable,
    parse_x402_payload,
    prepare_payment,
    read_daily_spent,
    select_requirement,
    wallet_key_exists,
)

if TYPE_CHECKING:
    from rine.types import DecryptedMessage, MessageRead


class PayRefused(Exception):
    """A payment that cannot go ahead; :attr:`status` is the line the tool returns."""

    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


def status_for_error(err: X402Error) -> str:
    """Map an ``X402Error`` from select/reserve to a typed ``rine_pay`` status string."""
    if err.code == X402ErrorCode.ALREADY_PAID:
        return f"status: already-paid — {err.message}"
    if err.code == X402ErrorCode.WALLET_BUSY:
        return f"status: wallet-busy — {err.message}"
    if err.code == X402ErrorCode.INAUTHENTIC_SENDER:
        return f"status: inauthentic-quote — {err.message}"
    if err.code == X402ErrorCode.SENDER_UNVERIFIABLE:
        return f"status: sender-unverifiable — {err.message}"
    reason = err.details.get("reason")
    detail = reason if isinstance(reason, str) else err.code
    return f"status: policy-refused — {detail}: {err.message}"


def _refuse_above_auto_pay(
    config_dir: str, agent_id: str, pr: dict[str, object], read: PolicyRead
) -> None:
    """Refuse (WITHOUT reserving) when the quote is above the auto-pay threshold.

    Runs a read-only ``select_requirement`` (no debit) purely to evaluate ``isAutoPayable``,
    mirroring the MCP ordering (gate before reserve).
    """
    policy = read.policy
    daily = read_daily_spent(config_dir, agent_id)
    try:
        requirement = select_requirement(pr, policy, daily)
    except X402Error as err:
        raise PayRefused(status_for_error(err)) from err
    if policy is None or not is_auto_payable(policy, requirement):
        threshold = policy.auto_pay_threshold if policy else None
        raise PayRefused(
            f"status: above-auto-pay-threshold — quote exceeds autoPayThreshold "
            f"({threshold}); call without auto_pay to authorise explicitly."
        )


def pay_inputs(
    config_dir: str, message_id: str, quote: DecryptedMessage
) -> tuple[str, dict[str, object]]:
    """The paying agent's id and the quote's ``PaymentRequired``.

    Raises:
        PayRefused: The message has no recipient, is not a quote, or cannot be read as one.
    """
    if not quote.to_agent_id:
        raise PayRefused(f"status: not-payment-required — message {message_id} has no recipient.")
    agent_id = str(quote.to_agent_id)
    if quote.type != MessageType.X402_PAYMENT_REQUIRED:
        raise PayRefused(
            f"status: not-payment-required — message {quote.id} is type '{quote.type}'."
        )
    if not wallet_key_exists(config_dir, agent_id):
        raise PayRefused(
            f"status: no-wallet — agent {agent_id} has no wallet (run `rine wallet create`)."
        )
    if quote.plaintext is None:
        raise PayRefused(
            f"status: not-payment-required — message {quote.id} could not be decrypted."
        )
    try:
        return agent_id, parse_x402_payload(quote.plaintext)
    except Exception as err:  # noqa: BLE001 — malformed quote → typed refusal, never a crash
        raise PayRefused(
            f"status: not-payment-required — no PaymentRequired in {quote.id}: {err}"
        ) from err


def prepare_pay(
    config_dir: str,
    agent_id: str,
    quote: DecryptedMessage,
    pr: dict[str, object],
    read: PolicyRead,
    *,
    auto_pay: bool,
    allow_repay: bool,
    emit_marker: bool,
) -> PreparedPayment:
    """Prepare (sign+reserve) the payment under the policy as ``read`` judged it.

    Raises:
        PayRefused: Any refusal. Nothing was sent, and a pre-reserve refusal never debits.
    """
    if auto_pay:
        _refuse_above_auto_pay(config_dir, agent_id, pr, read)
    try:
        return prepare_payment(
            config_dir,
            agent_id,
            pr,
            quote=quote,
            message_id=str(quote.id),
            force=allow_repay,
            add_marker=emit_marker,
            policy_read=read,
        )
    except X402Error as err:
        raise PayRefused(status_for_error(err)) from err


def pay_success(sent: MessageRead, prepared: PreparedPayment) -> str:
    """Render the ``payment-submitted`` status (amounts stay OUT of the marker plane)."""
    req = prepared.requirement
    return (
        f"status: payment-submitted — sent x402_payment {sent.id} in conversation "
        f"{sent.conversation_id} (network={req.get('network')}, asset={req.get('asset')}, "
        f"amount={req.get('amount')}, pay_to={req.get('payTo')})."
    )
