# Zack D.–Style Health Shorts (Free Cloud Option A)

A lightweight, **zero-GPU, zero-Codespace** pipeline that automates 30–45s vertical (`1080x1920`) human body & health explainer Shorts entirely on **GitHub Actions + free APIs**.

Why this is fast:
- **No PyTorch, no Chromium, no Node/Remotion, no heavy devcontainer.**
- Dependencies install in seconds on `ubuntu-latest`.
- Every run outputs a ready-to-post `final.mp4` as a **GitHub Actions Artifact** (and optionally auto-uploads to YouTube).

---

## Pipeline Flow

1. **Topic Queue (`topics.json`)** — Starts with 10 curated, medically accurate human body topics + `verified_facts`.
2. **Script + Fact-Check (`scripts/generate_short.py`)** — Auto-failover across **Gemini** → **Groq** → **OpenRouter** (`openrouter/free`), plus a second fact-check pass against `verified_facts`.
3. **3D Anatomy Keyframes (9:16)** — Locked medical cutaway style prompt via **Cloudflare Workers AI** (`@cf/black-forest-labs/flux-1-schnell`) → **Pollinations.ai** fallback → procedural mock card.
4. **Voiceover + Dynamic Captions** — Free neural TTS via **`edge-tts`** with word-level timestamps rendered into bold, uppercase, yellow-highlighted ASS captions.
5. **Motion Assembly** — Per-scene **FFmpeg** `zoompan` animations (`punch_in`, `zoom_in`, `zoom_out`, `pan_up`, `pan_down`) synced strictly to each scene's audio duration + optional ducked `assets/bgm.mp3`.
6. **YouTube Upload (`scripts/upload_youtube.py`)** — Optional auto-upload via YouTube Data API v3 (`containsSyntheticMedia: true`).

---

## Quick Setup on GitHub (Skip Codespaces!)

1. **Push these files** to a **public** GitHub repo (public repos get unlimited free standard GitHub Actions minutes).
2. **Add Secrets** in **Settings → Secrets and variables → Actions → New repository secret**:
   - At least **one** LLM key:
     - `GEMINI_API_KEY` (free tier from Google AI Studio)
     - `GROQ_API_KEY` (free tier from Groq Console)
     - `OPENROUTER_API_KEY` (free tier using `openrouter/free`)
   - At least **one** image generator key:
     - `CF_ACCOUNT_ID` + `CF_API_TOKEN` (Cloudflare Workers AI — 10,000 Neurons/day free)
     - or `POLLINATIONS_API_KEY` (free key from `enter.pollinations.ai`)
   - Optional YouTube auto-upload secrets (generate locally once with `python scripts/get_youtube_token.py`):
     - `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN`
3. **Run immediately:** Go to the **Actions** tab → **Daily Zack D Style Health Short** → **Run workflow**.
   - Check `mock: true` on your first test to verify video rendering with zero API keys.
   - Download the rendered MP4 straight from the workflow's **Artifacts** section.

---

## Run Locally (Optional)

```bash
cp .env.example .env
pip install -r requirements.txt

# Zero-key smoke test (real voiceover + animated captions + mock 3D cards)
python scripts/generate_short.py --mock

# Full generation using your .env API keys
python scripts/generate_short.py --mark-done
```

> **Note:** Always review generated health Shorts before setting `YT_PRIVACY=public`, keep `topics.json` grounded in verified medical sources, and keep synthetic media disclosures enabled.
