#!/usr/bin/env python3
"""Generate a Zack D.-style vertical (1080x1920) human body / health Short.

Free-tier friendly pipeline (no PyTorch, no GPU, no Chromium):
  1. Topic selection from topics.json (or --topic)
  2. Script + 3D cutaway scene prompts via Gemini -> Groq -> OpenRouter
  3. Fact-check verification pass against verified_facts
  4. 9:16 3D anatomy keyframes via Cloudflare Workers AI -> Pollinations -> mock card
  5. Per-scene narration + word-level timestamps via edge-tts
  6. Dynamic Zack D.-style ASS captions + FFmpeg zoompan assembly
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import re
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import edge_tts
import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
TOPICS_FILE = ROOT_DIR / "topics.json"
OUTPUT_DIR = ROOT_DIR / "output"
ASSETS_DIR = ROOT_DIR / "assets"

WIDTH = 1080
HEIGHT = 1920
FPS = 30

STYLE_PREFIX = (
    "Clean 3D medical cutaway render, glossy translucent human anatomy, "
    "Pixar-inspired educational explainer style, dramatic studio rim lighting, "
    "soft dark teal-navy medical backdrop, single ultra-clear focal organ or structure, "
    "high contrast, depth of field, vertical 9:16 composition, no text, no labels, no watermark. "
)

CAMERA_MOTIONS = ("zoom_in", "pan_up", "zoom_out", "punch_in", "pan_down")

FALLBACK_MOCK_SCENES = [
    {
        "narration": "Everyone says swallowed gum stays in your stomach for seven years.",
        "visual_prompt": "Translucent glowing human torso cutaway showing a bright pink piece of chewing gum traveling down the esophagus into the stomach",
        "camera_motion": "punch_in",
    },
    {
        "narration": "As soon as it lands, stomach acid strips away the sugar and mint flavor.",
        "visual_prompt": "Macro 3D cutaway inside the stomach with glowing amber gastric fluid swirling around a glossy pink gum piece",
        "camera_motion": "zoom_in",
    },
    {
        "narration": "But the rubbery synthetic base refuses to break down like normal food.",
        "visual_prompt": "Close-up 3D molecular rubbery gum base resisting glowing enzyme droplets inside a stylized translucent stomach",
        "camera_motion": "pan_up",
    },
    {
        "narration": "Instead, rhythmic waves of muscle push it straight through your intestines.",
        "visual_prompt": "3D cross-section of coiled glossy intestines with soft blue motion arrows guiding the intact gum forward",
        "camera_motion": "pan_down",
    },
    {
        "narration": "Within one to three days, it exits completely unharmed — unless you swallow tons at once.",
        "visual_prompt": "Clean stylized 3D translucent body silhouette showing a glowing green exit path with a calm studio rim light",
        "camera_motion": "zoom_out",
    },
]


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "health-short"


def load_topics() -> list[dict[str, Any]]:
    if not TOPICS_FILE.exists():
        raise FileNotFoundError(f"Missing {TOPICS_FILE}")
    return json.loads(TOPICS_FILE.read_text(encoding="utf-8"))


def save_topics(topics: list[dict[str, Any]]) -> None:
    TOPICS_FILE.write_text(json.dumps(topics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def pick_topic(custom_topic: str | None) -> tuple[dict[str, Any], int | None]:
    if custom_topic:
        return (
            {
                "id": slugify(custom_topic),
                "topic": custom_topic.strip(),
                "hook": "",
                "verified_facts": [],
                "status": "pending",
            },
            None,
        )

    topics = load_topics()
    for idx, entry in enumerate(topics):
        if entry.get("status", "pending") == "pending":
            return entry, idx

    raise RuntimeError("No pending topics left in topics.json. Add more topics or pass --topic.")


def extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not locate JSON object in model response:\n{raw[:400]}")
    return json.loads(cleaned[start : end + 1])


def call_gemini(system_prompt: str, user_prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.75,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(url, params={"key": api_key}, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_openai_compatible(base_url: str, api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.75,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = requests.post(base_url, headers=headers, json=payload, timeout=60)
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code} ({model}): {resp.text[:300]}")
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    # Strip reasoning blocks if a reasoning model emits them
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


def call_llm(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    providers = []
    if os.getenv("GEMINI_API_KEY", "").strip():
        providers.append(("gemini", lambda: call_gemini(system_prompt, user_prompt)))
    if os.getenv("GROQ_API_KEY", "").strip():
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        primary_groq = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        groq_models = list(
            dict.fromkeys([primary_groq, "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"])
        )
        for gm in groq_models:
            providers.append(
                (
                    f"groq:{gm}",
                    lambda m=gm: call_openai_compatible(
                        "https://api.groq.com/openai/v1/chat/completions",
                        groq_key,
                        m,
                        system_prompt,
                        user_prompt,
                    ),
                )
            )
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        providers.append(
            (
                "openrouter",
                lambda: call_openai_compatible(
                    "https://openrouter.ai/api/v1/chat/completions",
                    os.getenv("OPENROUTER_API_KEY", "").strip(),
                    os.getenv("OPENROUTER_MODEL", "openrouter/free").strip(),
                    system_prompt,
                    user_prompt,
                ),
            )
        )

    errors: list[str] = []
    for name, fn in providers:
        try:
            text = fn()
            return name, text
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")

    if not providers:
        raise RuntimeError("No LLM API key configured (GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY).")
    raise RuntimeError("All configured LLM providers failed: " + " | ".join(errors))


def generate_script(topic_entry: dict[str, Any], mock: bool) -> dict[str, Any]:
    if mock:
        return {
            "provider": "mock",
            "title": "What ACTUALLY Happens If You Swallow Gum? #Shorts",
            "description": (
                "Does swallowed chewing gum really stay inside your stomach for 7 years? "
                "Here is the real anatomy breakdown.\n\n"
                "Educational explainer only — not medical advice.\n#Shorts #HumanBody #HealthFacts #Anatomy"
            ),
            "tags": ["shorts", "human body", "health facts", "anatomy", "science", "did you know"],
            "scenes": FALLBACK_MOCK_SCENES,
        }

    system_prompt = (
        "You are a viral educational Shorts scriptwriter specializing in Zack D. Films-style "
        "human body and health explainers. Write tight, punchy, medically accurate scripts "
        "designed for 30-45 seconds (~95-125 words total) across exactly 5 to 6 visual scenes. "
        "Structure: 1) Hook in scene 1 (0-3s curiosity gap), 2) 3D anatomical mechanism in scenes 2-4, "
        "3) surprising biological twist or payoff + smooth loop back in the final scene. "
        "Avoid medical fearmongering, diagnostic claims, or cures. "
        "Return STRICT JSON ONLY with keys: title, description, tags (list), scenes (list of objects "
        "with narration, visual_prompt, camera_motion where camera_motion is one of: "
        "zoom_in, zoom_out, pan_up, pan_down, punch_in). Do NOT put on-screen text inside visual_prompt."
    )

    facts_block = ""
    if topic_entry.get("verified_facts"):
        facts_block = "Verified facts to stay strictly faithful to:\n- " + "\n- ".join(
            topic_entry["verified_facts"]
        )

    hook_hint = f"\nSuggested hook angle: {topic_entry['hook']}" if topic_entry.get("hook") else ""

    user_prompt = (
        f"Topic: {topic_entry['topic']}{hook_hint}\n\n"
        f"{facts_block}\n\n"
        "Include a short educational disclaimer line in description and #Shorts in title/description."
    )

    provider, raw = call_llm(system_prompt, user_prompt)
    script = extract_json_object(raw)

    # Validate scenes
    scenes = script.get("scenes", [])
    if not isinstance(scenes, list) or len(scenes) < 3:
        raise ValueError(f"LLM returned invalid scenes list: {scenes!r}")

    for i, sc in enumerate(scenes):
        if sc.get("camera_motion") not in CAMERA_MOTIONS:
            sc["camera_motion"] = CAMERA_MOTIONS[i % len(CAMERA_MOTIONS)]

    # Fact-check pass when verified_facts are present
    if topic_entry.get("verified_facts"):
        script = fact_check_script(script, topic_entry["verified_facts"])

    script["provider"] = provider
    return script


def fact_check_script(script: dict[str, Any], verified_facts: list[str]) -> dict[str, Any]:
    system_prompt = (
        "You are a cautious medical fact-checker. Review the draft YouTube Short script against the "
        "verified facts. Fix ONLY inaccurate, exaggerated, or unsafe medical claims while preserving "
        "the punchy storytelling rhythm, scene count, visual_prompts, and camera_motion values. "
        "Return STRICT JSON ONLY with the exact same schema."
    )
    user_prompt = (
        "Verified facts:\n- "
        + "\n- ".join(verified_facts)
        + "\n\nDraft JSON:\n"
        + json.dumps(script, ensure_ascii=False)
    )
    try:
        _, raw = call_llm(system_prompt, user_prompt)
        checked = extract_json_object(raw)
        if isinstance(checked.get("scenes"), list) and len(checked["scenes"]) == len(script["scenes"]):
            return checked
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Fact-check pass skipped due to error: {exc}")
    return script


def generate_image_cloudflare(prompt: str, out_path: Path) -> bool:
    account_id = os.getenv("CF_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CF_API_TOKEN", "").strip()
    if not (account_id and api_token):
        return False

    model = os.getenv("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    payload: dict[str, Any] = {"prompt": prompt}
    if "flux" in model:
        payload["steps"] = 6
    else:
        payload["width"] = 768
        payload["height"] = 1344

    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    resp.raise_for_status()
    content_type = resp.headers.get("content-type", "")
    if "application/json" in content_type:
        data = resp.json()
        img_b64 = data.get("result", {}).get("image")
        if not img_b64:
            raise ValueError(f"Unexpected Cloudflare response: {str(data)[:300]}")
        out_path.write_bytes(base64.b64decode(img_b64))
    else:
        out_path.write_bytes(resp.content)
    return True


def generate_image_pollinations(prompt: str, out_path: Path, seed: int) -> bool:
    api_key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    if not api_key:
        return False

    url = f"https://gen.pollinations.ai/image/{quote(prompt)}"
    params = {"model": "flux", "width": 768, "height": 1344, "seed": seed, "nologo": "true"}
    headers = {"Authorization": f"Bearer {api_key}"}
    resp = requests.get(url, params=params, headers=headers, timeout=90)
    if not resp.ok:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    content_type = resp.headers.get("content-type", "")
    if not content_type.startswith("image/"):
        raise RuntimeError(f"Unexpected content-type '{content_type}': {resp.text[:250]}")
    out_path.write_bytes(resp.content)
    return True


def render_mock_keyframe(scene_index: int, total: int, visual_prompt: str, out_path: Path) -> None:
    """Create a clean 3D-inspired medical studio placeholder card for offline/mock testing."""
    img = Image.new("RGB", (WIDTH, HEIGHT), (8, 22, 34))
    draw = ImageDraw.Draw(img)

    # Vertical deep teal-to-navy gradient
    palettes = [
        ((10, 44, 62), (255, 102, 138)),
        ((12, 38, 56), (255, 180, 62)),
        ((18, 30, 58), (112, 220, 255)),
        ((10, 46, 52), (98, 240, 192)),
        ((16, 32, 54), (175, 140, 255)),
    ]
    base_col, glow_col = palettes[scene_index % len(palettes)]

    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(base_col[0] * (1 - 0.55 * t))
        g = int(base_col[1] * (1 - 0.55 * t))
        b = int(base_col[2] * (1 - 0.45 * t))
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

    # Stylized glowing anatomical orb placeholder
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    cx, cy = WIDTH // 2, int(HEIGHT * 0.41)
    od.ellipse((cx - 300, cy - 300, cx + 300, cy + 300), fill=(*glow_col, 70))
    od.ellipse((cx - 210, cy - 210, cx + 210, cy + 210), fill=(*glow_col, 135))
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=45))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(img)
    # Crisp inner glossy rings to evoke a cutaway sphere
    draw.ellipse((cx - 190, cy - 190, cx + 190, cy + 190), outline=(235, 250, 255), width=6)
    draw.ellipse((cx - 135, cy - 135, cx + 135, cy + 135), outline=glow_col, width=4)
    draw.arc((cx - 160, cy - 160, cx + 160, cy + 160), 210, 310, fill=(255, 255, 255), width=8)

    # Subtle scene label (top safe area)
    font_small = ImageFont.load_default()
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            font_small = ImageFont.truetype(candidate, 34)
            font_body = ImageFont.truetype(candidate, 28)
            break
    else:
        font_body = font_small

    draw.text((70, 120), f"MOCK 3D KEYFRAME  {scene_index + 1}/{total}", fill=(170, 225, 240), font=font_small)
    wrapped = textwrap.fill(visual_prompt, width=40)
    draw.multiline_text((70, 185), wrapped, fill=(130, 175, 195), font=font_body, spacing=10)

    img.save(out_path, quality=95)


def normalize_to_vertical(img_path: Path) -> None:
    """Center-crop and upscale any generated keyframe to crisp 1080x1920."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        target_ratio = WIDTH / HEIGHT
        src_ratio = im.width / im.height
        if src_ratio > target_ratio:
            new_w = int(im.height * target_ratio)
            left = (im.width - new_w) // 2
            im = im.crop((left, 0, left + new_w, im.height))
        elif src_ratio < target_ratio:
            new_h = int(im.width / target_ratio)
            top = (im.height - new_h) // 2
            im = im.crop((0, top, im.width, top + new_h))
        im = im.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        im.save(img_path, quality=95)


def generate_keyframe(scene_idx: int, total: int, visual_prompt: str, out_path: Path, mock: bool) -> str:
    full_prompt = STYLE_PREFIX + visual_prompt.strip()
    if mock:
        render_mock_keyframe(scene_idx, total, visual_prompt, out_path)
        return "mock"

    try:
        if generate_image_cloudflare(full_prompt, out_path):
            normalize_to_vertical(out_path)
            return "cloudflare"
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Cloudflare image generation failed (scene {scene_idx + 1}): {exc}")

    try:
        if generate_image_pollinations(full_prompt, out_path, seed=1000 + scene_idx):
            normalize_to_vertical(out_path)
            return "pollinations"
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Pollinations image generation failed (scene {scene_idx + 1}): {exc}")

    print(f"[warn] Falling back to stylized mock keyframe for scene {scene_idx + 1}")
    render_mock_keyframe(scene_idx, total, visual_prompt, out_path)
    return "mock-fallback"


async def _synthesize_scene_tts(
    text: str, audio_path: Path, voice: str, rate: str, pitch: str
) -> list[dict[str, Any]]:
    """Synthesize a single scene with edge-tts and collect word timestamps (seconds)."""
    kwargs: dict[str, Any] = {"voice": voice, "rate": rate, "pitch": pitch}
    try:
        communicate = edge_tts.Communicate(text, boundary="WordBoundary", **kwargs)
    except TypeError:
        communicate = edge_tts.Communicate(text, **kwargs)

    words: list[dict[str, Any]] = []
    with audio_path.open("wb") as f:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                f.write(chunk["data"])
            elif ctype == "WordBoundary":
                start = chunk["offset"] / 10_000_000.0
                dur = max(0.05, chunk["duration"] / 10_000_000.0)
                token = str(chunk.get("text", "")).strip()
                if token:
                    words.append({"text": token, "start": start, "end": start + dur})
    return words


def synthesize_tts(text: str, audio_path: Path) -> list[dict[str, Any]]:
    voice = os.getenv("TTS_VOICE", "en-US-ChristopherNeural").strip()
    rate = os.getenv("TTS_RATE", "+10%").strip()
    pitch = os.getenv("TTS_PITCH", "-2Hz").strip()
    return asyncio.run(_synthesize_scene_tts(text, audio_path, voice, rate, pitch))


def get_audio_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return float(result.stdout.strip())


def make_fallback_words(text: str, duration: float) -> list[dict[str, Any]]:
    tokens = text.split()
    if not tokens:
        return []
    step = duration / len(tokens)
    return [
        {"text": tok, "start": i * step, "end": (i + 1) * step}
        for i, tok in enumerate(tokens)
    ]


def format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    cs = int(round((seconds - math.floor(seconds)) * 100))
    if cs >= 100:
        secs += 1
        cs = 0
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def build_ass_subtitles(scene_word_groups: list[list[dict[str, Any]]], ass_path: Path, words_per_chunk: int = 3) -> None:
    """Build bold, uppercase, word-highlighted Shorts captions (Zack D. style)."""
    header = """[Script Info]
Title: ZackD Style Health Short Captions
ScriptType: v4.00+
WrapStyle: 0
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,84,&H00FFFFFF,&H0000E6FF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,8,4,2,80,80,520,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    for words in scene_word_groups:
        for i in range(0, len(words), words_per_chunk):
            chunk = words[i : i + words_per_chunk]
            for active_idx, active_word in enumerate(chunk):
                ev_start = active_word["start"]
                ev_end = chunk[active_idx + 1]["start"] if active_idx + 1 < len(chunk) else active_word["end"]
                ev_end = max(ev_end, ev_start + 0.08)

                rendered_parts = []
                for j, w in enumerate(chunk):
                    clean = escape_ass_text(w["text"].upper())
                    if j == active_idx:
                        # Bright yellow pop with slight scale bounce
                        rendered_parts.append(r"{\c&H0000E6FF&\fscx112\fscy112}" + clean + r"{\r}")
                    else:
                        rendered_parts.append(clean)

                dialogue_text = " ".join(rendered_parts)
                lines.append(
                    f"Dialogue: 0,{format_ass_time(ev_start)},{format_ass_time(ev_end)},Default,,0,0,0,,{dialogue_text}"
                )

    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def zoompan_filter(motion: str, frames: int) -> str:
    """Smooth 30fps zoom/pan animation on a 1080x1920 image."""
    frames = max(frames, 15)
    # Render from 2x source size internally so zoompan doesn't shimmer/jitter
    if motion == "zoom_out":
        z_expr = f"max(1.0,1.16-0.16*on/{frames})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "punch_in":
        z_expr = f"min(1.22,1.02+0.20*pow(on/{frames},0.6))"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_up":
        z_expr = "1.14"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*(1-on/{frames})"
    elif motion == "pan_down":
        z_expr = "1.14"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*(on/{frames})"
    else:  # zoom_in
        z_expr = f"min(1.18,1.0+0.18*on/{frames})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"

    return (
        f"scale=2160:3840:force_original_aspect_ratio=increase,"
        f"crop=2160:3840,"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS},"
        f"eq=contrast=1.06:saturation=1.10,"
        f"vignette=angle=PI/5,"
        f"format=yuv420p"
    )


def render_scene_clip(image_path: Path, audio_path: Path, clip_path: Path, motion: str, duration: float) -> None:
    padded_dur = duration + 0.14
    frames = int(math.ceil(padded_dur * FPS))
    vf = zoompan_filter(motion, frames)
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-i",
        str(audio_path),
        "-vf",
        vf,
        "-af",
        f"apad=whole_dur={padded_dur:.3f}",
        "-t",
        f"{padded_dur:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-b:a",
        "192k",
        str(clip_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def assemble_final_video(
    clip_paths: list[Path],
    ass_path: Path,
    final_path: Path,
    bgm_path: Path | None,
) -> None:
    concat_file = final_path.parent / "concat.txt"
    concat_lines = [f"file '{p.resolve()}'" for p in clip_paths]
    concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    # Escape ASS path safely for FFmpeg subtitles filter
    escaped_ass = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")

    merged_path = final_path.parent / "merged_raw.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(merged_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    if bgm_path and bgm_path.exists():
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(merged_path),
            "-stream_loop",
            "-1",
            "-i",
            str(bgm_path),
            "-filter_complex",
            (
                f"[0:v]subtitles='{escaped_ass}'[v];"
                f"[1:a]volume=0.09,aloop=loop=-1:size=2e+09[bg];"
                f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[a]"
            ),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(final_path),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(merged_path),
            "-vf",
            f"subtitles='{escaped_ass}'",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(final_path),
        ]

    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    merged_path.unlink(missing_ok=True)
    concat_file.unlink(missing_ok=True)


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")

    parser = argparse.ArgumentParser(description="Generate a Zack D.-style human body / health Short.")
    parser.add_argument("--topic", type=str, default=None, help="Custom topic override.")
    parser.add_argument("--mock", action="store_true", help="Run offline mock mode (no API keys needed).")
    parser.add_argument(
        "--mark-done",
        action="store_true",
        help="Mark the selected topic as done in topics.json after successful render.",
    )
    args = parser.parse_args()

    topic_entry, topic_idx = pick_topic(args.topic)
    run_slug = topic_entry.get("id") or slugify(topic_entry["topic"])
    run_dir = OUTPUT_DIR / run_slug
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Topic: {topic_entry['topic']}")
    script = generate_script(topic_entry, mock=args.mock)
    (run_dir / "script.json").write_text(json.dumps(script, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[2/5] Script ready via {script['provider']} ({len(script['scenes'])} scenes)")

    clip_paths: list[Path] = []
    scene_word_groups: list[list[dict[str, Any]]] = []
    cumulative_offset = 0.0
    image_providers: list[str] = []

    for i, scene in enumerate(script["scenes"]):
        img_path = run_dir / f"scene_{i:02d}.png"
        aud_path = run_dir / f"scene_{i:02d}.mp3"
        clip_path = run_dir / f"scene_{i:02d}.mp4"

        print(f"[3/5] Scene {i + 1}/{len(script['scenes'])}: generating 3D keyframe + voiceover...")
        img_src = generate_keyframe(i, len(script["scenes"]), scene["visual_prompt"], img_path, mock=args.mock)
        image_providers.append(img_src)

        scene_words = synthesize_tts(scene["narration"], aud_path)
        scene_dur = get_audio_duration(aud_path)
        if not scene_words:
            scene_words = make_fallback_words(scene["narration"], scene_dur)

        scene_word_groups.append(
            [
                {
                    "text": w["text"],
                    "start": cumulative_offset + w["start"],
                    "end": cumulative_offset + w["end"],
                }
                for w in scene_words
            ]
        )

        render_scene_clip(img_path, aud_path, clip_path, scene["camera_motion"], scene_dur)
        clip_paths.append(clip_path)
        cumulative_offset += scene_dur + 0.14

    ass_path = run_dir / "captions.ass"
    print("[4/5] Building dynamic captions + assembling final 1080x1920 MP4...")
    build_ass_subtitles(scene_word_groups, ass_path)

    bgm_file = ASSETS_DIR / "bgm.mp3"
    final_path = run_dir / "final.mp4"
    assemble_final_video(clip_paths, ass_path, final_path, bgm_file if bgm_file.exists() else None)

    metadata = {
        "slug": run_slug,
        "topic": topic_entry["topic"],
        "title": script["title"],
        "description": script["description"],
        "tags": script.get("tags", []),
        "duration_seconds": round(cumulative_offset, 2),
        "llm_provider": script["provider"],
        "image_providers": image_providers,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "video_path": str(final_path),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Expose latest run path for GitHub Actions
    latest_pointer = OUTPUT_DIR / "latest.txt"
    latest_pointer.write_text(str(run_dir) + "\n", encoding="utf-8")

    used_real_images = any(p not in ("mock", "mock-fallback") for p in image_providers)
    if args.mark_done and topic_idx is not None and not args.mock:
        if used_real_images:
            topics = load_topics()
            topics[topic_idx]["status"] = "done"
            topics[topic_idx]["generated_at"] = metadata["generated_at"]
            save_topics(topics)
            print(f"[info] Marked '{run_slug}' as done in topics.json")
        else:
            print(f"[warn] Leaving '{run_slug}' as pending because all scenes fell back to mock keyframes.")

    print(f"[5/5] Done! Video saved to: {final_path} ({metadata['duration_seconds']}s)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"[error] FFmpeg failed:\n{exc.stderr.decode(errors='replace')}", file=sys.stderr)
        raise SystemExit(1) from exc
