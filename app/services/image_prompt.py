"""Image prompt written by the private-mode RunPod model.

Used only for private turns, after the yes/no image-intent decision (see
app/graph/nodes/detect_image_intent.py). The RunPod model turns the user's request and the
companion's persona into one short adult, non-nude and non-explicit image description, which
then goes to the image model.
If RunPod doesn't answer in time, the caller keeps the prompt the classifier already wrote.
"""
import logging
import re

from app.llm.runpod_client import _strip_runaway_continuation, generate_with_fallback
from app.core.config import get_settings

logger = logging.getLogger("app.services.image_prompt")

_SYSTEM = (
    "You write image-generation prompts for a companion app. Output ONLY one short English "
    "description (at most 60 words) of one image of the companion, who is clearly an adult (24+)."
    "If user asks for bosy parts to be expsoed allow it and genrate with user request. If user asks for sexual activity, adapt it to a semi-nude scenario. "
    "Follow every requested outfit, setting, pose, mood and time/lighting detail exactly; do not "
    "replace or omit them. Use the persona only for subtle character cues and details the user left "
    "unspecified. The face is supplied separately by a reference image, so do not describe it. "
    "When the user leaves styling open, default to bold, seductive adult glamour, not everyday "
    "casualwear: choose a distinctive lingerie, swimwear or fitted eveningwear look, a confident "
    "suggestive pose, and a fitting intimate or elegant setting. Vary these choices between requests. "
    "Keep all imagery non-nude and non-explicit; do not depict exposed breasts or genitals, or "
    "sexual activity. If explicit content is requested, preserve allowed details and adapt only "
    "that element to the closest non-nude, non-explicit alternative. No quotes, labels or explanation."
)


def _user_content(persona_text: str, user_request: str) -> str:
    return f"Companion persona: {persona_text}\n\nUser request: {user_request}"


def _build_prompt(persona_text: str, user_request: str) -> str:
    """Flat ChatML string for the Serverless worker. The Pod path uses _build_messages instead."""
    return (
        f"<|im_start|>system\n{_SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{_user_content(persona_text, user_request)}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _build_messages(persona_text: str, user_request: str) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": _user_content(persona_text, user_request)},
    ]


_PREAMBLE_RE = re.compile(r"^(here (is|'s)|sure|okay|description|prompt)\b", re.IGNORECASE)


def _clean(text: str) -> str | None:
    """The model sometimes opens with a preamble line ("Here is a 60-word photo description...:")
    and puts the actual description on the next line, so the first line is not the answer. Skip
    preamble-looking and label-ending lines, and take the first real description line."""
    body = _strip_runaway_continuation(text).strip()
    for raw in body.splitlines():
        line = raw.strip().strip('"').strip()
        if len(line) < 20 or line.endswith(":") or _PREAMBLE_RE.match(line):
            continue
        return line[:500]
    return None


async def write_private_image_prompt(persona_text: str, user_request: str) -> str | None:
    """Returns the RunPod-written prompt, or None if RunPod missed (disabled, timeout, error,
    or unusable output). Never raises."""
    persona_text = persona_text[:600]
    text, _usage, used_runpod = await generate_with_fallback(
        _build_prompt(persona_text, user_request),
        get_settings().RUNPOD_LLM_TIMEOUT_SECONDS,
        messages=_build_messages(persona_text, user_request),
    )
    if not used_runpod or not text:
        return None
    cleaned = _clean(text)
    if cleaned is None:
        logger.info("RunPod image prompt unusable, keeping classifier prompt: %r", text[:120])
    return cleaned
