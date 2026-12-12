"""LangGraph checkpointer selection.

`CHECKPOINT_BACKEND=memory` (default): in-process MemorySaver — fine for
local dev / a single worker, state is lost on restart.

`CHECKPOINT_BACKEND=redis`: persists checkpoints in Redis so sessions
survive restarts and work across multiple API workers. Requires the
`langgraph-checkpoint-redis` package; if it isn't installed we log a
warning and fall back to MemorySaver rather than hard-failing startup.
"""
import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from app.core.config import get_settings

logger = logging.getLogger("app.graph.checkpointer")

_checkpointer: BaseCheckpointSaver | None = None


def get_checkpointer() -> BaseCheckpointSaver:
    global _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    settings = get_settings()
    if settings.CHECKPOINT_BACKEND == "redis":
        try:
            from langgraph.checkpoint.redis import RedisSaver

            saver = RedisSaver.from_conn_string(settings.REDIS_URL)
            saver.setup()
            _checkpointer = saver
            logger.info("Using Redis checkpointer at %s", settings.REDIS_URL)
            return _checkpointer
        except ImportError:
            logger.warning(
                "CHECKPOINT_BACKEND=redis but langgraph-checkpoint-redis is not installed; "
                "falling back to in-memory checkpointing. `pip install langgraph-checkpoint-redis` to fix."
            )

    _checkpointer = MemorySaver()
    logger.info("Using in-memory checkpointer (state will not survive a restart)")
    return _checkpointer
