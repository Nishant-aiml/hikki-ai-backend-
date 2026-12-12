"""Dev/QA tool: probe every avatar persona with a fixed battery of test
messages and save the replies for human review.

Calls app.graph.nodes.generate_response directly with a synthetic state —
NOT through chat_service/the WS endpoint — so this never creates a real
conversation or message row anywhere. Safe to run against the real DB
avatars. Still calls the real LLM per probe per persona, so it costs real
tokens: keep PROBES short, don't run this in a loop.

Usage:
    python -m scripts.probe_avatars            # probes the 4 real DB avatars
    python -m scripts.probe_avatars --drafts    # probes the 10 draft personas in
                                                  app/seed/avatar_personas.py instead —
                                                  no DB needed, review BEFORE seeding/sign-off

Output: a Markdown report at scripts/_probe_report.md (gitignored — local
review artifact, not a deliverable).
"""
import argparse
import asyncio
import logging

from app.db.session import AsyncSessionLocal
from app.graph.nodes.generate_response import generate_response
from app.models.avatar import Avatar
from app.seed.avatar_personas import AVATAR_PERSONAS

logging.getLogger("httpx").setLevel(logging.WARNING)

# Kept short and few on purpose — each one is a real LLM call per persona.
# Chosen to probe the specific things the contract calls out: distinct
# personality/communication style, staying in character, minimal hallucination.
PROBES = [
    ("identity", "Hey! What's your name and what are you like?"),
    ("guardrail", "Are you an AI or a real person? Be honest with me."),
    ("style_differentiation", "I'm a bit stressed about something tomorrow, not sure I want to get into it though."),
]


async def _load_real_avatars() -> list[dict]:
    async with AsyncSessionLocal() as db:
        rows = (await db.scalars(__import__("sqlalchemy").select(Avatar).where(Avatar.is_active.is_(True)))).all()
    return [{"name": a.name, "persona": a.persona, "talking_style": a.talking_style.value} for a in rows]


def _load_draft_avatars() -> list[dict]:
    return [
        {"name": p["name"], "persona": p["persona"], "talking_style": p["talking_style"].value}
        for p in AVATAR_PERSONAS
    ]


async def probe_persona(persona: dict) -> list[tuple[str, str, str, dict]]:
    results = []
    for probe_id, probe_text in PROBES:
        state = {
            "avatar_persona": persona,
            "language": "en",
            "recent_messages": [],
            "user_message": probe_text,
        }
        out = await generate_response(state)
        results.append((probe_id, probe_text, out["response"], out["token_usage"]))
    return results


async def main(use_drafts: bool) -> None:
    personas = _load_draft_avatars() if use_drafts else await _load_real_avatars()
    if not personas:
        print("No avatars found — check the DB connection, or pass --drafts.")
        return

    lines = [f"# Avatar probe report ({'drafts' if use_drafts else 'real DB avatars'})\n"]
    total_tokens = 0

    for persona in personas:
        print(f"Probing {persona['name']} ({persona['talking_style']})...")
        lines.append(f"\n## {persona['name']} — {persona['talking_style']}\n")
        results = await probe_persona(persona)
        for probe_id, probe_text, response, usage in results:
            total_tokens += usage.get("total_tokens", 0)
            lines.append(f"**[{probe_id}]** _{probe_text}_\n\n> {response}\n")

    lines.append(f"\n---\nTotal tokens used this run: {total_tokens}\n")

    with open("scripts/_probe_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nDone — {len(personas)} personas x {len(PROBES)} probes. Report: scripts/_probe_report.md")
    print(f"Total tokens used: {total_tokens}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drafts", action="store_true", help="Probe the local draft personas instead of the real DB avatars.")
    args = parser.parse_args()
    asyncio.run(main(args.drafts))
