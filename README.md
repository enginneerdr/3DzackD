# 3DzackD

Automated 9:16 medical education Shorts pipeline.

## Workflow

The GitHub Actions workflow runs every Monday at 10:00 UTC and can also be started manually.

It generates a script, performs a second LLM fact-check against a trusted-source prompt set,
downloads 3D cutaway images, creates voiceover and timed captions, renders a vertical video,
and optionally uploads it privately to YouTube.

## Required GitHub Actions secrets

- `OPENROUTER_API_KEY`, `GROQ_API_KEY`, or `GEMINI_API_KEY`
- `YOUTUBE_CLIENT_ID`
- `YOUTUBE_CLIENT_SECRET`
- `YOUTUBE_REFRESH_TOKEN`

## Optional repository variables

- `OPENROUTER_MODEL`
- `GROQ_MODEL`
- `GEMINI_MODEL`
- `EDGE_TTS_VOICE`
- `YOUTUBE_PRIVACY` (`private`, `unlisted`, or `public`)

## Local run

```bash
python -m pip install -r requirements.txt
sudo apt-get update && sudo apt-get install -y ffmpeg
OPENROUTER_API_KEY=... MEDICAL_TOPIC="How the heart pumps blood" python scripts/pipeline.py
```