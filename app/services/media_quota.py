"""Voice top-up checks and billing against the backend team's `subscription_*` tables.

A voice call needs `wallet.balance_seconds` (top-up only, the plan's included voice seconds are not
used). This service checks the balance before the call connects, caps the call at that balance, and
records the seconds used so their backend can track usage and restrict the user.

Images are not handled here: the backend sends an `image_allowed` flag with each message.

Writes take the caller's session and DO NOT commit. Each voice charge is keyed by a unique `ref`
(the ledger and usage log both enforce it), and a per-user transaction-scoped advisory lock
serialises concurrent writes for one user.

Voice usage records (names inferred from the image rows the backend team already writes, awaiting
their confirmation):
  usagelog(feature='voice', units=<seconds>, source='wallet', ref='voice:<id>') and
  wallettransaction(reason='voice_usage', delta_seconds=-<seconds>).
"""
import logging
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.billing import (
    UsageLog,
    VoiceCallBilling,
    VoiceWallet,
    WalletTransaction,
)

logger = logging.getLogger("app.services.media_quota")


@dataclass(frozen=True)
class VoiceCallTicket:
    session_id: int
    max_seconds: int


async def _lock_user(db: AsyncSession, user_id: uuid.UUID) -> None:
    """Held until the surrounding transaction ends. Two charges for the same user queue up here
    instead of both reading the same remaining balance."""
    await db.execute(text("select pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": f"media_quota:{user_id}"})


async def get_voice_balance_seconds(db: AsyncSession, user_id: uuid.UUID) -> int:
    balance = await db.scalar(select(VoiceWallet.balance_seconds).where(VoiceWallet.user_id == user_id))
    return max(0, int(balance or 0))


async def start_voice_call(
    db: AsyncSession, user_id: uuid.UUID, min_seconds: int, now: datetime | None = None
) -> VoiceCallTicket | None:
    """Open a billing record for a call, or None when the top-up balance is below `min_seconds`.
    `max_seconds` is the balance right now: the longest this call may run. Does not commit."""
    now = now or datetime.now(timezone.utc)
    await _lock_user(db, user_id)
    balance = await get_voice_balance_seconds(db, user_id)
    if balance < max(1, min_seconds):
        return None
    call = VoiceCallBilling(max_seconds=balance, seconds_billed=0, started_at=now, user_id=user_id)
    db.add(call)
    await db.flush()
    return VoiceCallTicket(session_id=call.id, max_seconds=balance)


async def finish_voice_call(
    db: AsyncSession, user_id: uuid.UUID, session_id: int, elapsed_seconds: float, now: datetime | None = None
) -> int:
    """Bill a finished call: whole seconds used (rounded up), never more than the call was allowed.
    Returns the seconds billed. Safe to call twice for one call: the second call bills nothing.
    Does not commit."""
    now = now or datetime.now(timezone.utc)
    await _lock_user(db, user_id)

    call = await db.get(VoiceCallBilling, session_id)
    if call is None or call.user_id != user_id or call.ended_at is not None:
        return 0

    billed = min(max(0, math.ceil(elapsed_seconds)), call.max_seconds)
    call.ended_at = now
    call.seconds_billed = billed
    if billed > 0:
        ref = f"voice:{session_id}"
        # GREATEST keeps the balance from going negative if a second call spent it in the meantime.
        wallet_id = await db.scalar(
            update(VoiceWallet)
            .where(VoiceWallet.user_id == user_id)
            .values(balance_seconds=func.greatest(VoiceWallet.balance_seconds - billed, 0))
            .returning(VoiceWallet.id)
        )
        if wallet_id is None:
            logger.error("Voice call %s billed %ss but user %s has no wallet row", session_id, billed, user_id)
        else:
            db.add(
                WalletTransaction(
                    wallet_id=wallet_id, delta_seconds=-billed, delta_images=0, reason="voice_usage", ref=ref, created_at=now
                )
            )
            db.add(UsageLog(feature="voice", units=billed, source="wallet", ref=ref, created_at=now, user_id=user_id))
    await db.flush()
    return billed
