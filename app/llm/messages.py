"""Multimodal-ready message building.

Milestone 1 only ever passes plain text. This helper exists so Milestone
2/3 (image sharing, video calls) can attach media to a turn — Gemini's
content-list format ({"type": "image_url"/"media", ...}) — WITHOUT any
changes to the graph or LLM client. Nothing here decodes/generates media
today; it's the extension point, not the feature.
"""
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage


class MediaPart(TypedDict):
    type: Literal["image_url", "video_url"]
    url: str


def build_human_message(text: str, media: list[MediaPart] | None = None) -> HumanMessage:
    if not media:
        return HumanMessage(content=text)

    # TODO(Milestone 2/3): once image/video sharing lands, translate `media`
    # into the provider's multimodal content-part format here. Gemini accepts
    # a content list like [{"type": "text", "text": ...}, {"type": "image_url", "image_url": ...}].
    content: list[dict] = [{"type": "text", "text": text}]
    for part in media:
        content.append({"type": part["type"], part["type"]: part["url"]})
    return HumanMessage(content=content)
