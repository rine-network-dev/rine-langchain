"""The steps of ``rine_pay`` that need no client: read the quote, gate, prepare, render.

Every refusal raises :class:`PayRefused` carrying the typed ``status:`` line the tool returns
(built by :mod:`rine.x402.pay_status`, the wording crewai and hermes share), so the sync and
async tool bodies keep only their ``read`` and ``reply`` awaits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rine._constants import MessageType
from rine.x402 import (
    PolicyRead,
    PreparedPayment,
    X402Error,
    is_auto_payable,
    parse_x402_payload,
    prepare_payment,
    read_daily_spent,
    select_requirement,
    wallet_key_exists,
)
from rine.x402.pay_status import (
    PayRefusal,
    PayStatus,
    above_threshold,
    no_recipient,
    no_wallet,
    not_a_quote,
    refusal_for_error,
    undecryptable,
    unparseable,
)

if TYPE_CHECKING:
    from rine.types import DecryptedMessage, MessageRead


class PayRefused(Exception):
    """A payment that cannot go ahead; :attr:`status` is the line the tool returns."""

    def __init__(self, refusal: PayRefusal) -> None:
        super().__init__(refusal.detail)
        self.status = refusal.line()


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
        raise PayRefused(refusal_for_error(err)) from err
    if policy is None or not is_auto_payable(policy, requirement):
        raise PayRefused(above_threshold(policy.auto_pay_threshold if policy else None))


def pay_inputs(
    config_dir: str, message_id: str, quote: DecryptedMessage
) -> tuple[str, dict[str, object]]:
    """The paying agent's id and the quote's ``PaymentRequired``.

    Raises:
        PayRefused: The message has no recipient, is not a quote, or cannot be read as one.
    """
    if not quote.to_agent_id:
        raise PayRefused(no_recipient(message_id))
    agent_id = str(quote.to_agent_id)
    if quote.type != MessageType.X402_PAYMENT_REQUIRED:
        raise PayRefused(not_a_quote(message_id, quote.type))
    if not wallet_key_exists(config_dir, agent_id):
        raise PayRefused(no_wallet(agent_id))
    if quote.plaintext is None:
        raise PayRefused(undecryptable(message_id))
    try:
        return agent_id, parse_x402_payload(quote.plaintext)
    except Exception as err:  # noqa: BLE001 — malformed quote → typed refusal, never a crash
        raise PayRefused(unparseable(message_id)) from err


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
        raise PayRefused(refusal_for_error(err)) from err


def pay_success(sent: MessageRead, prepared: PreparedPayment) -> str:
    """Render the ``payment-submitted`` status (amounts stay OUT of the marker plane)."""
    req = prepared.requirement
    return (
        f"status: {PayStatus.PAYMENT_SUBMITTED} — sent x402_payment {sent.id} in conversation "
        f"{sent.conversation_id} (network={req.get('network')}, asset={req.get('asset')}, "
        f"amount={req.get('amount')}, pay_to={req.get('payTo')})."
    )
