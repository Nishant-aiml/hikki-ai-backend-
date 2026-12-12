"""Node: persona-consistent response generation.

Builds a system prompt from the avatar's persona config via
app/graph/persona_prompt.py (shared with voice calls — same persona, same
rules, two output modalities) — then calls the LLM through the single
client wrapper (app/llm/client.py) for the in-character reply.

This node no longer decides push_to_pay/upgrade_message itself — grading
(app/graph/nodes/grade_engagement.py) and the routing edge in
app/graph/graph.py decide, BEFORE this node runs, whether the turn even
needs a real persona reply at all (a gated turn skips this node entirely
and goes to gate_response.py instead). Keeping response generation and
monetization grading as separate concerns/calls means this node never has
to think about anything except being in character.

PRIVATE-MODE RunPod routing (2026-10-02): for a private turn, with
RUNPOD_PRIVATE_LLM_ENABLED on, this tries the self-hosted RunPod model
FIRST — never "starts on Groq, switches to RunPod"; every private turn is
a fresh attempt. Raced against RUNPOD_LLM_TIMEOUT_SECONDS
(app/llm/runpod_client.py's generate_with_fallback) so a user never waits
longer for a private reply than a normal turn already takes — on a miss
(disabled/unconfigured/timeout/error), falls straight through to the exact
same client_for_turn() path a normal turn would use, for this turn only.
grade_engagement.py/detect_image_intent.py never route to RunPod at all —
that endpoint can't do structured output, only this node's plain-text
reply is a fit.
"""
import asyncio
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.config import get_settings
from app.core.gender_forms import fix_gender_forms, fix_marathi_gender_forms
from app.core.refusal import deflection_line, is_explicit_conversation, is_refusal
from app.core.reply_guard import REWRITE_NOTES, fix_address, needs_rewrite
from app.graph.persona_prompt import build_system_prompt, reply_example_lines
from app.graph.state import ConversationState
from app.i18n import bridge
from app.i18n.detect import HI_DEV, conversation_lang, is_marathi, language_cue
from app.llm.client import LLMClient, TokenUsage, client_for_turn
from app.llm.runpod_client import generate_runpod_fallback, generate_with_fallback
from app.services.private_memory import render_facts_for_prompt
from app.core.clock import now_ist

logger = logging.getLogger("app.graph.generate_response")


def _build_runpod_prompt(system_prompt: str, recent_messages: list[dict], user_message: str) -> str:
    """The RunPod endpoint takes one flat prompt string (confirmed live — see
    app/llm/runpod_client.py). Uses ChatML, the chat format Hermes-3 was trained on, instead of an
    ad-hoc "Name: text" transcript: with the plain transcript the model dropped the user's name
    and facts from history in a live test (2026-10-04). ChatML lets it treat history as real
    turns. Turn markers are also the stop sequences, see runpod_client.py."""
    parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>\n"]
    for turn in recent_messages:
        role = "user" if turn["role"] == "user" else "assistant"
        parts.append(f"<|im_start|>{role}\n{turn['content']}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_message}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def _has_real_text(text: str | None) -> bool:
    """False for None/empty and for a reply that is only the multi-message separator and
    whitespace (seen live 2026-10-19: a Pod reply that was just "|||"), which would render as an
    empty bubble. Such a reply is treated as a miss so the normal client answers instead."""
    return bool(text) and bool(text.replace("|||", "").strip())


async def _identity(value: str) -> str:
    return value


async def generate_response(state: ConversationState, llm_client: LLMClient | None = None) -> dict:
    persona = state["avatar_persona"]
    private = state.get("private", False)

    system_prompt = build_system_prompt(
        persona,
        state["language"],
        user_gender=state.get("user_gender", "male"),
        image_intent=state.get("image_intent", False),
        pending_image_prompt=state.get("pending_image_prompt"),
        image_quota_exceeded=state.get("image_quota_exceeded", False),
        now=now_ist(),
        private=private,
    )
    if state.get("private_facts"):
        system_prompt = system_prompt + "\n\n" + render_facts_for_prompt(state["private_facts"])
    # State the reply language outright for the clear cases (plain English, Devanagari, Marathi):
    # the self-hosted model otherwise answers nearly everything in Hinglish.
    lang, lang_usage = await conversation_lang(state["user_message"], state.get("recent_messages", []), private=private)
    bridged = bridge.enabled() and (is_marathi(lang) or lang == HI_DEV)
    # Marathi-only for now (2026-11-30, explicit scope decision) — a real crisis helpline (Tele-MANAS,
    # 14416), hard-coded in app/i18n/bridge.py, not left to the model or to translation fidelity.
    crisis = bridged and is_marathi(lang) and state.get("engagement_signal") == "vulnerable"
    if bridged:
        # Marathi / Devanagari user: the model writes Hinglish and bridge.localize_reply() converts it.
        # It also gets an English gloss of the message so it understands what was actually said.
        system_prompt += "\n\n" + (bridge.MARATHI_PIVOT_NOTE if is_marathi(lang) else bridge.HINDI_DEV_NOTE)
        if gloss := await bridge.understand(state["user_message"], lang):
            system_prompt += "\n\n" + bridge.understanding_note(gloss, state["user_message"])
    elif cue := language_cue(state["user_message"], resolved_lang=lang):
        system_prompt = system_prompt + "\n\n## About this message\n\n" + cue
    from app.voice.speech_text import detect_emotion_hint
    if em_hint := detect_emotion_hint(state["user_message"]):
        system_prompt = system_prompt + "\n\n## Emotional awareness\n\n" + em_hint

    async def _finalize(text: str) -> str:
        """Gender and address fixes on the Hinglish the model wrote, then (Marathi / Devanagari users
        only) the language bridge. Everything else passes straight through."""
        from app.llm.sarvam_client import _strip_reasoning_tags

        text = _in_gender(_strip_reasoning_tags(text))
        if bridged:
            localized = await bridge.localize_reply(text, lang, avatar_gender=persona.get("gender"))
            if localized != text:
                logger.info("Reply localized for %s (conversation=%s)", lang, state.get("conversation_id"))
            if is_marathi(lang):
                # Marathi has its own verb morphology, different from the Hindi/Hinglish _in_gender()
                # already ran above on the pre-translation draft (app/core/gender_forms.py) — this
                # runs on the actual final text the user reads (2026-12-01, closes a known gap).
                fixed = fix_marathi_gender_forms(localized, persona.get("gender"))
                if fixed != localized:
                    logger.info("Marathi gender forms corrected (conversation=%s)", state.get("conversation_id"))
                localized = fixed
            if crisis:
                localized = bridge.with_crisis_line(localized)
                logger.info("Marathi crisis helpline appended (conversation=%s)", state.get("conversation_id"))
            return localized
        return text

    def _in_gender(text: str) -> str:
        # Strict avatar-gender guard (see app/core/gender_forms.py): models slip on first-person
        # Hindi verb forms even when told not to, so every reply is rewritten before it leaves.
        fixed = fix_address(fix_gender_forms(text, persona.get("gender"), persona.get("name")))
        if fixed != text:
            logger.info("Gender forms corrected (conversation=%s): %r -> %r", state.get("conversation_id"), text[:80], fixed[:80])
        return fixed

    prior_usage = TokenUsage.model_validate(
        state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    ) + lang_usage

    # llm_client explicitly passed (tests only, see callers' signatures) always bypasses RunPod
    # routing entirely — this path is otherwise only ever reached by the real graph.
    settings = get_settings()
    recent_messages = state.get("recent_messages", [])
    explicit_convo = is_explicit_conversation(state["user_message"], recent_messages)
    has_runpod_cfg = bool(getattr(settings, "RUNPOD_LLM_POD_URL", None) or getattr(settings, "RUNPOD_LLM_ENDPOINT_ID", None))
    use_runpod = (settings.RUNPOD_PRIVATE_LLM_ENABLED if private else settings.RUNPOD_NORMAL_LLM_ENABLED) or (
        explicit_convo and has_runpod_cfg
    )
    pod_tried = False

    # Marathi chats: the model must not see its own earlier replies in Marathi (it copies their
    # mistakes), so the avatar's recent turns are shown to it as simple Hinglish. Cached per message.
    llm_history = recent_messages
    if bridged and is_marathi(lang) and recent_messages:
        tail = recent_messages[-6:]
        pivoted = await asyncio.gather(
            *[bridge.to_pivot(m["content"]) if m["role"] != "user" else _identity(m["content"]) for m in tail]
        )
        llm_history = [{**m, "content": c} for m, c in zip(tail, pivoted)]

    async def _try_runpod(note: str = "", force: bool = False) -> tuple[str | None, TokenUsage]:
        sys_text = system_prompt + ("\n\n" + note if note else "")
        runpod_prompt = _build_runpod_prompt(sys_text, llm_history, state["user_message"])
        # Plain role/content messages for the Pod path (the server applies the model's own chat
        # template); the ChatML string above is only for the Serverless worker's flat prompt.
        runpod_messages = [{"role": "system", "content": sys_text}]
        for turn in llm_history:
            runpod_messages.append(
                {"role": "user" if turn["role"] == "user" else "assistant", "content": turn["content"]}
            )
        runpod_messages.append({"role": "user", "content": state["user_message"]})
        caller = generate_runpod_fallback if force else generate_with_fallback
        text, usage, used = await caller(
            runpod_prompt, settings.RUNPOD_LLM_TIMEOUT_SECONDS, messages=runpod_messages
        )
        return (text if used and text else None), usage

    if llm_client is None and use_runpod:
        pod_tried = True
        pod_text, pod_usage = await _try_runpod()
        if _has_real_text(pod_text) and not is_refusal(pod_text):
            # Copying a sample line or repeating its own earlier message reads as a bot at once,
            # so ask again (up to twice) with a short note instead of sending it.
            examples = reply_example_lines()
            for _ in range(2):
                reason = needs_rewrite(pod_text, examples, llm_history)
                if not reason:
                    break
                logger.warning("Reply rewritten (%s, conversation=%s): %r", reason, state.get("conversation_id"), pod_text[:80])
                retry_text, retry_usage = await _try_runpod(REWRITE_NOTES[reason])
                pod_usage = pod_usage + retry_usage
                if _has_real_text(retry_text) and not is_refusal(retry_text):
                    pod_text = retry_text
                else:
                    break
            combined_usage = prior_usage + pod_usage
            logger.info("Reply provider: RunPod (private=%s, conversation=%s)", private, state.get("conversation_id"))
            return {"response": await _finalize(pod_text), "token_usage": combined_usage.model_dump()}
        # Miss (disabled/unconfigured/timeout/error) or the Pod itself refused — fall through to
        # the normal path below, exactly as if RunPod routing didn't exist for this turn.

    client = llm_client or client_for_turn(private)

    messages = [SystemMessage(content=system_prompt)]
    for turn in llm_history:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        else:
            messages.append(AIMessage(content=turn["content"]))
    messages.append(HumanMessage(content=state["user_message"]))

    try:
        response_text, usage = await client.agenerate(messages)
    except Exception as exc:
        # Normal chat primary (Sarvam) failed — fall back to RunPod (Gemma 3 27B Pod) when configured.
        if llm_client is None and not pod_tried:
            logger.warning("Primary LLM failed (%s: %s), trying RunPod fallback", type(exc).__name__, exc)
            pod_text, pod_usage = await _try_runpod(force=True)
            if _has_real_text(pod_text) and not is_refusal(pod_text):
                combined_usage = prior_usage + pod_usage
                return {"response": await _finalize(pod_text), "token_usage": combined_usage.model_dump()}
        raise

    combined_usage = prior_usage + usage
    logger.info(
        "Reply provider: fallback/normal client (private=%s, runpod_tried=%s, conversation=%s)",
        private, pod_tried, state.get("conversation_id"),
    )

    if is_refusal(response_text):
        logger.warning(
            "Provider refusal intercepted (conversation=%s private=%s): %r",
            state.get("conversation_id"), private, response_text[:80],
        )
        if llm_client is None and not pod_tried:
            pod_text, pod_usage = await _try_runpod(force=True)
            combined_usage = combined_usage + pod_usage
            if _has_real_text(pod_text) and not is_refusal(pod_text):
                return {"response": await _finalize(pod_text), "token_usage": combined_usage.model_dump()}
        response_text = deflection_line(state.get("language"))

    return {"response": await _finalize(response_text), "token_usage": combined_usage.model_dump()}
