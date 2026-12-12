"""Simplest possible way to actually chat with an avatar — just run this.

Usage:
    python -m scripts.chat_cli                    # chats with Riya
    python -m scripts.chat_cli --avatar Ananya     # chats with a different avatar by name

Type a message and hit Enter. Type "quit" to exit. Works with zero setup
right now because AUTH_DISABLED_FOR_TESTING is on (see .env) — every request
just uses standard library urllib, no extra dependency needed. Once real
auth is back on, add an Authorization header to the two requests below.
"""
import argparse
import json
import urllib.request

BASE_URL = "http://127.0.0.1:8000"


def _post(path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def _get(path: str) -> dict | list:
    with urllib.request.urlopen(f"{BASE_URL}{path}") as resp:
        return json.loads(resp.read())


def chat(avatar_name: str) -> None:
    avatars = _get("/api/avatars")
    avatar = next((a for a in avatars if a["name"].lower() == avatar_name.lower()), None)
    if avatar is None:
        names = ", ".join(a["name"] for a in avatars)
        print(f"No avatar named '{avatar_name}'. Available: {names}")
        return

    conversation = _post("/api/conversations", {"avatar_id": avatar["id"]})
    print(f"Chatting with {avatar['name']} ({avatar['talking_style']}). Language: {conversation['language']}")
    print("Type a message and press Enter. Type 'quit' to exit.\n")

    while True:
        text = input("you> ")
        if text.strip().lower() == "quit":
            break
        if not text.strip():
            continue

        reply = _post(f"/api/conversations/{conversation['id']}/messages", {"content": text})
        print(f"{avatar['name']}> {reply['message']['content']}")
        if reply.get("push_to_pay"):
            print(f"   [push_to_pay] {reply.get('upgrade_message')}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--avatar", default="Riya", help="Avatar name to chat with (default: Riya)")
    args = parser.parse_args()
    chat(args.avatar)
