from app.core.chunking import CHUNK_DELIMITER, MAX_CHUNKS, as_readable_text, split_into_chunks


def test_no_delimiter_returns_single_chunk() -> None:
    assert split_into_chunks("hey what's up") == ["hey what's up"]


def test_splits_on_delimiter() -> None:
    content = f"aree sach me?{CHUNK_DELIMITER}kaise pata chala usse"
    assert split_into_chunks(content) == ["aree sach me?", "kaise pata chala usse"]


def test_strips_and_drops_empty_chunks() -> None:
    content = f"  hey  {CHUNK_DELIMITER}{CHUNK_DELIMITER}  you there?  "
    assert split_into_chunks(content) == ["hey", "you there?"]


def test_caps_at_max_chunks_by_folding_the_tail_back_together() -> None:
    parts = [f"msg{i}" for i in range(MAX_CHUNKS + 2)]
    content = CHUNK_DELIMITER.join(parts)
    chunks = split_into_chunks(content)
    assert len(chunks) == MAX_CHUNKS
    assert chunks[:-1] == parts[: MAX_CHUNKS - 1]
    assert chunks[-1] == CHUNK_DELIMITER.join(parts[MAX_CHUNKS - 1 :])


def test_readable_text_replaces_delimiter_with_newline() -> None:
    content = f"hey{CHUNK_DELIMITER}you there?"
    assert as_readable_text(content) == "hey\nyou there?"


def test_readable_text_is_unchanged_without_delimiter() -> None:
    assert as_readable_text("just one line") == "just one line"


def test_tolerates_malformed_two_pipe_delimiter() -> None:
    # Real live output (2026-09-24 probe run): the model occasionally emits "||" instead of
    # "|||" — must still split cleanly, not leak a raw "||" into the middle of a chunk.
    content = "that sounds really heavy.||i'm right here, okay?"
    assert split_into_chunks(content) == ["that sounds really heavy.", "i'm right here, okay?"]


def test_readable_text_tolerates_malformed_two_pipe_delimiter() -> None:
    content = "that sounds really heavy.||i'm right here, okay?"
    assert as_readable_text(content) == "that sounds really heavy.\ni'm right here, okay?"


def test_does_not_split_on_a_single_pipe() -> None:
    # A single "|" is plausible in real content (e.g. shorthand, a pasted table) — only 2+
    # consecutive pipes are treated as the delimiter.
    assert split_into_chunks("option A | option B") == ["option A | option B"]
