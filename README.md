# Zack D.–Style Health Shorts (Phase 2 — Real 3D Anatomy)

Automated 30–45s vertical (`1080x1920`) human body & health explainer Shorts pipeline on **GitHub Actions + free APIs + real open-source 3D anatomy**.

---

## What Changed in Phase 2

- **100% Anatomically Accurate 3D Geometry:** Replaces guessed AI organ blobs with **verified [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) (© DBCLS, CC BY 4.0)** STL meshes mapped in [`assets/anatomy_catalog.json`](assets/anatomy_catalog.json).
- **Headless Blender 4.0 Cycles Renderer (`scripts/render_blender.py`):** Smooth subsurface-scattering (SSS) Zack D.–style polymer shaders, 3-point warm-key / cool-cyan-rim studio lighting, AgX color management, real hollow Boolean cutaway cross-sections, glowing gastric fluid / bubbles, expanding knuckle cavitation bubbles, and 6-shot camera choreography.
- **Energetic Higher-Hz Male Voiceover:** Groq Orpheus (`canopylabs/orpheus-v1-english`, default `daniel`) with expressive direction tags (`[excited]`, `[fast paced]`, `[punchy]`) + clean FFmpeg pitch/pace lift (`VOICE_PITCH_FACTOR=1.06`, `VOICE_TEMPO=1.04`) applied *before* Groq Whisper (`whisper-large-v3-turbo`) so selective yellow emphasis captions stay locked verbatim.
- **Optional Kaggle Dual-T4 GPU Runner (`kaggle/render_anatomy_gpu.py`):** Render full multi-frame ray-traced Cycles camera orbits on Kaggle's free 2× NVIDIA T4 GPUs.

---

## Pipeline Flow

1. **Topic Queue (`topics.json`)** — Curated human body topics grounded in `verified_facts`.
2. **AV Screenplay + Fact-Check (`scripts/generate_short.py`)** — Auto-failover across **Gemini** → **Groq** (`openai/gpt-oss-120b`) → **OpenRouter** (`openrouter/free`), with anti-jargon & medical accuracy editing.
3. **3D Visuals (`VISUAL_ENGINE=blender`)** — Downloads & caches BodyParts3D STLs into `assets/meshes/` (gitignored) and renders 6 ray-traced Blender Cycles shots. Falls back cleanly to **Cloudflare Workers AI** → **Pollinations.ai** if a topic isn't in `assets/anatomy_catalog.json`.
4. **Voiceover + Yellow Emphasis Captions** — Groq Orpheus (`daniel`) + Whisper word timestamps → crisp white/selective-yellow (`#FFE600`) ASS captions synced to each spoken word.
5. **Assembly + SFX** — FFmpeg `hqdn3d` Cycles smoothing, `zoompan` / multi-frame sequence assembly, procedural ambient bed + cut whooshes.
6. **YouTube Upload (`scripts/upload_youtube.py`)** — Optional auto-upload with `containsSyntheticMedia: true` and automatic **BodyParts3D CC BY 4.0** attribution.

---

## GitHub Actions Setup

- **Secrets:** `GROQ_API_KEY` (required for script + Orpheus voice + Whisper), optional `POLLINATIONS_API_KEY` / `CF_*` fallback, optional `YT_CLIENT_ID` / `YT_CLIENT_SECRET` / `YT_REFRESH_TOKEN`.
- **Optional Repository Variables (tune without code edits):**
  - `VISUAL_ENGINE`: `blender` (default) | `auto` | `ai`
  - `BLENDER_SAMPLES`: `24` (default; raise to `32–48` for even cleaner frames)
  - `BLENDER_FRAMES_PER_SCENE`: `1` (default fast CPU mode; use `24–48` on Kaggle GPU)
  - `ORPHEUS_VOICE`: `daniel` (default brighter male) | `austin` | `troy` (deeper)
  - `VOICE_PITCH_FACTOR`: `1.06` (`+6%` Hz; `1.0` = unmodified)
  - `VOICE_TEMPO`: `1.04` (`+4%` pace)

---

## Attribution & License Notice

3D anatomy meshes used by this pipeline are from **BodyParts3D**, © The Database Center for Life Science (DBCLS), licensed under **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**. Educational explainer only — not medical advice.
