"""Skin-tone matching for generated images.

Generated faces drift from their reference in color: in practice FLUX outputs came out less red
than the reference face and lightness varied per person. This shifts the generated face's skin
color toward the reference's, inside a feathered face mask, so the tone matches without
regenerating anything (CPU only, no GPU cost).

Works in LAB color space so lightness and color are adjusted independently. Only the mean is
shifted, not the contrast, so texture and detail stay as generated. `strength` below 1.0 keeps
some of the generated tone in case the reference's lighting differs from the target scene.
"""
import logging

import cv2
import numpy as np

from app.core.config import get_settings

logger = logging.getLogger("app.services.skin_tone")

_FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _detect_largest_face(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def _skin_patch_lab_mean(bgr: np.ndarray, face) -> np.ndarray:
    """Mean LAB of the face's central patch — skips hair and background at the box edges."""
    x, y, w, h = face
    cx, cy = x + w // 2, y + h // 2
    r = max(4, int(min(w, h) * 0.22))
    patch = bgr[cy - r : cy + r, cx - r : cx + r].astype(np.float32) / 255.0
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return lab.mean(axis=0)


def _reference_skin_lab(reference_bgr: np.ndarray) -> np.ndarray:
    face = _detect_largest_face(reference_bgr)
    if face is not None:
        return _skin_patch_lab_mean(reference_bgr, face)
    # Reference crops are already face-centered, so a central region is a reasonable fallback
    # when the detector misses (e.g. an unusual angle or lighting).
    h, w = reference_bgr.shape[:2]
    center = (w // 4, h // 4, w // 2, h // 2)
    return _skin_patch_lab_mean(reference_bgr, center)


def match_skin_tone(output_png: bytes, reference_bytes: bytes) -> bytes:
    """Returns output_png with its face's skin tone shifted toward the reference's.

    Returns the original bytes untouched if the output has no detectable face or the reference
    can't be decoded — this is a quality improvement, never a reason to fail a generation.
    """
    settings = get_settings()
    if not settings.SKIN_TONE_MATCH_ENABLED:
        return output_png

    out_bgr = cv2.imdecode(np.frombuffer(output_png, np.uint8), cv2.IMREAD_COLOR)
    ref_bgr = cv2.imdecode(np.frombuffer(reference_bytes, np.uint8), cv2.IMREAD_COLOR)
    if out_bgr is None or ref_bgr is None:
        logger.warning("Skin-tone match skipped: could not decode output or reference image.")
        return output_png

    face = _detect_largest_face(out_bgr)
    if face is None:
        logger.info("Skin-tone match skipped: no face detected in generated image.")
        return output_png

    target_lab = _reference_skin_lab(ref_bgr)
    current_lab = _skin_patch_lab_mean(out_bgr, face)
    shift = (target_lab - current_lab) * settings.SKIN_TONE_MATCH_STRENGTH

    x, y, w, h = face
    mask = np.zeros(out_bgr.shape[:2], np.float32)
    # Inner-face ellipse, not the full detection box: the box's edges pick up hair and background,
    # and shifting those was what showed as a warm patch along the face's outer edge.
    cv2.ellipse(mask, (x + w // 2, y + h // 2), (int(w * 0.33), int(h * 0.42)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(4.0, w * 0.10))[..., None]

    lab = cv2.cvtColor(out_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab = lab + shift * mask
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    lab[..., 1:] = np.clip(lab[..., 1:], -127, 127)
    corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    corrected = np.clip(corrected * 255.0, 0, 255).astype(np.uint8)

    logger.info(
        "Skin-tone match applied: shift L=%.1f a=%.1f b=%.1f (strength %.2f)",
        shift[0], shift[1], shift[2], settings.SKIN_TONE_MATCH_STRENGTH,
    )
    ok, encoded = cv2.imencode(".png", corrected)
    return encoded.tobytes() if ok else output_png
