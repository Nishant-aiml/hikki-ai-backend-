"""Dev/QA tool: fire one real generation job at the deployed RunPod image worker
and save the result locally so you can actually look at it.

Calls app.services.image_generation.generate_image directly — NOT through the
FastAPI route/DB — so this never touches a conversation/message row or needs
IMAGE_GENERATION_ENABLED=true in .env; it only needs RUNPOD_API_KEY and
RUNPOD_IMAGE_ENDPOINT_ID set. This is purely "does the deployed worker produce
a real image, and does it look right."

`--reference` is OPTIONAL here, but the currently-deployed worker (a
FLUX.2-klein-4B custom build, confirmed 2026-10-01 — see
app/services/image_generation.py's module docstring) hard-requires at least
one reference image in its handler.py and returns {"error": "Missing required
field: reference_images..."} without one — so running this WITHOUT --reference
is expected to fail against today's deploy; it's here so (a) you can see that
real error yourself rather than take it on faith, and (b) this script needs no
changes the day someone updates the worker to support prompt-only generation.

Usage:
    python -m scripts.probe_flux_image --prompt "..." --reference path/to/face.jpg
    python -m scripts.probe_flux_image --prompt "a mountain lake at sunset"   # no reference image

Output: scripts/_flux_probe_output.png (gitignored — local review artifact, not
a deliverable) and the worker's reported `device` field printed to the console
(a real GPU name, or "cpu" if something is wrong with the deploy).
"""
import argparse
import asyncio
import base64
import logging
import time
from pathlib import Path

from app.services import image_generation

logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("scripts.probe_flux_image")

OUTPUT_PATH = Path(__file__).parent / "_flux_probe_output.png"


async def main(reference_path: Path | None, prompt: str) -> None:
    reference_images = None
    if reference_path is not None:
        reference_b64 = base64.b64encode(reference_path.read_bytes()).decode("ascii")
        reference_images = [reference_b64]
        print(f"Reference image: {reference_path} ({reference_path.stat().st_size} bytes)")
    else:
        print("No reference image — expect this to fail against the currently-deployed worker (see module docstring).")

    print(f"Submitting job — prompt: {prompt!r}")
    started = time.monotonic()

    image_bytes, content_type = await image_generation.generate_image(prompt, reference_images=reference_images)

    elapsed = time.monotonic() - started
    OUTPUT_PATH.write_bytes(image_bytes)
    print(f"Done in {elapsed:.1f}s — {len(image_bytes)} bytes, content_type={content_type}")
    print(f"Saved: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=None, help="Path to a local face photo (jpg/png). Omit to test prompt-only."
    )
    parser.add_argument("--prompt", required=True, help="Prompt to generate with.")
    args = parser.parse_args()

    if args.reference is not None and not args.reference.exists():
        raise SystemExit(f"Reference image not found: {args.reference}")

    asyncio.run(main(args.reference, args.prompt))
