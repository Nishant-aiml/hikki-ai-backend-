# avatar_faces

Curated reference photos, one per avatar, used as the face-conditioning
reference image for chat-triggered image generation (see
app/services/image_service.py `_find_local_avatar_face`).

**Naming:** filename must contain the avatar's id (the UUID from
`companion_companion.id` / `GET /api/avatars`) somewhere in it — the exact
prefix/separator doesn't matter, only that the id substring is present, e.g.:

    Ananya_82be3c1e-62bd-4ad7-b89f-6de1301f0a97.jpg

Accepted extensions: .jpg, .jpeg, .png, .webp

Not all 10 avatars need a file here — any avatar without one here falls back
to fetching Hikki's own `profile_pic` automatically (see that function's
docstring).
