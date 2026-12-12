"""Shared convention for splitting an avatar reply into WhatsApp-style
message bubbles ("aaj pt hai kya hua" / "meri boos ne tareef kri" as two
separate sends, not one paragraph) — see the chunking instruction in
app/graph/persona_prompt.py, which is the other half of this feature: the
model is told to separate distinct bubbles with CHUNK_DELIMITER, and this
module is what turns that back into a list for the API response.

Lives in app/core (no dependency on graph/services) so both
app/graph/nodes/load_context.py (reads persisted content back out for the
LLM's own history) and app/services/chat_service.py (splits it for the
client) can import it without a circular import — chat_service already
imports app.graph.graph, which imports load_context.
"""
import re

CHUNK_DELIMITER = "|||"
# Splitting/replacing on 2+ pipes, not an exact 3-pipe match: a live probe
# (scripts/probe_conversation_quality.py, 2026-09-24) caught the model
# occasionally emitting "||" instead of "|||" for a crisis-tone reply — an
# exact match on CHUNK_DELIMITER left that raw "||" sitting visibly in the
# middle of the text, exactly the kind of AI-glitch this feature exists to
# avoid. Real conversational text essentially never contains 2+ consecutive
# literal pipe characters, so this stays safe to treat as "the model meant
# the delimiter and undershot it" without risking a false split.
_DELIMITER_PATTERN = re.compile(r"\|{2,}")
# A hard cap so a malformed/runaway generation can't hand the client a huge
# list of tiny bubbles — the tail collapses back into one chunk instead of
# being dropped.
MAX_CHUNKS = 6


def split_into_chunks(content: str) -> list[str]:
    """Persisted `content` -> ordered list of short message bubbles.

    Content with no delimiter (history from before this feature, the
    gate/upgrade canned copy, voice-call transcripts — voice output isn't
    chunked, see persona_prompt.build_system_prompt's modality param)
    degrades to a single-item list holding the whole message, not an error.
    """
    parts = [p.strip() for p in _DELIMITER_PATTERN.split(content) if p.strip()]
    if not parts:
        return [content.strip()]
    if len(parts) > MAX_CHUNKS:
        parts = parts[: MAX_CHUNKS - 1] + [CHUNK_DELIMITER.join(parts[MAX_CHUNKS - 1 :])]
    return parts


def as_readable_text(content: str) -> str:
    """Persisted `content` -> plain multi-line text. Used wherever a stored
    message is fed back into an LLM's own context (recent_messages in
    load_context.py) so the model sees natural line breaks instead of the
    raw '|||' marker — that marker is a client-facing wire convention only,
    it should never show up inside a prompt or it risks teaching the model
    to imitate/malform it."""
    return _DELIMITER_PATTERN.sub("\n", content)
