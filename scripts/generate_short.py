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
    "Stylized 3D medical animation still frame, Zack D Films render aesthetic, smooth digital 3D sculpture, "
    "Blender Cycles and Octane render look, subtle subsurface scattering (SSS) semi-translucent human tissue, "
    "clean matte-gloss polymer shader with crisp specular highlights, anatomically accurate human organ shape and proportions, "
    "single continuous full-frame vertical composition with one centered focal organ and generous dark breathing room, "
    "macro 85mm lens, shallow depth of field bokeh, dramatic warm studio key light with crisp cool rim light, "
    "soft ambient occlusion, clean dark neutral charcoal-slate studio backdrop, pure physical organic anatomy only. "
)

CAMERA_MOTIONS = ("zoom_in", "pan_up", "zoom_out", "punch_in", "pan_down")

FALLBACK_MOCK_SCENES = [
    {
        "narration": "If you swallow chewing gum, it doesn't sit in your stomach for seven years.",
        "emphasis_words": ["seven years"],
        "vocal_direction": "dramatic",
        "visual_prompt": "Anatomically accurate translucent human throat and esophagus cross-section with a small pink wad of chewed gum sliding smoothly down toward the stomach",
        "camera_motion": "punch_in",
    },
    {
        "narration": "Your stomach acid strips the sugar off within minutes...",
        "emphasis_words": ["stomach acid", "minutes"],
        "vocal_direction": "intrigued",
        "visual_prompt": "Macro anatomical cross-section of a J-shaped human stomach with realistic folded rugae lining and pale amber gastric fluid enveloping a small pink wad of gum",
        "camera_motion": "zoom_in",
    },
    {
        "narration": "but the rubbery base? Your enzymes can't touch it.",
        "emphasis_words": ["rubbery base", "can't touch"],
        "vocal_direction": "serious",
        "visual_prompt": "Extreme macro 3D view of a glossy elastic pink wad of gum floating completely intact inside swirling translucent yellow stomach fluid above realistic stomach tissue folds",
        "camera_motion": "pan_up",
    },
    {
        "narration": "So wave after wave of muscle squeezes it straight through your intestines.",
        "emphasis_words": ["muscle squeezes", "intestines"],
        "vocal_direction": "authoritative",
        "visual_prompt": "Anatomically accurate translucent small intestine cutaway showing smooth muscular walls gently squeezing a tiny pink gum wad forward along the curved lumen",
        "camera_motion": "pan_down",
    },
    {
        "narration": "In one to three days, it leaves your body completely intact.",
        "emphasis_words": ["one to three days", "completely intact"],
        "vocal_direction": "matter-of-fact",
        "visual_prompt": "Clean stylized 3D anatomical torso cutaway showing realistic digestive tract curvature from stomach to colon with a faint glowing path and dark studio rim light",
        "camera_motion": "zoom_out",
    },
    {
        "narration": "Only swallowing huge piles over time can ever cause a blockage—one piece passes right through.",
        "emphasis_words": ["huge piles", "blockage"],
        "vocal_direction": "serious",
        "visual_prompt": "Close-up anatomical cross-section of a curved lower intestine segment with realistic smooth pink mucosa and a single small glossy pink gum piece passing effortlessly through",
        "camera_motion": "punch_in",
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
    snippet = cleaned[start : end + 1]
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        # Repair common LLM trailing commas before } or ]
        repaired = re.sub(r",(\s*[}\]])", r"\1", snippet)
        return json.loads(repaired)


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
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.75,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = requests.post(base_url, headers=headers, json=payload, timeout=60)
    if resp.status_code == 400 and "response_format" in resp.text:
        payload.pop("response_format", None)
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
            "visual_bible": {
                "hero_object": "one small glossy bubble-gum pink chewed wad, coin-sized, smooth dimpled surface",
                "tissue_palette": "healthy rose-coral smooth mucosal tissue with subtle subsurface scattering",
                "fluid_or_accent": "translucent pale amber gastric fluid with fine micro-bubbles",
                "studio_lighting": "warm softbox key light from upper-left, crisp cool cyan-white rim light, deep charcoal-slate backdrop",
            },
            "scenes": FALLBACK_MOCK_SCENES,
        }

    system_prompt = (
        "You are a lead scriptwriter & 3D director for Zack D. Films-style human body Shorts. "
        "Write ONE cohesive 6-scene Audio-Visual (AV) screenplay (total 75-92 words, ~26-31s spoken) "
        "in STRICT SECOND PERSON ('you', 'your') that sounds like an energetic friend narrating a movie trailer—NEVER a textbook.\n\n"
        "GOLDEN EXAMPLE (imitate this exact 2nd-person energy, simplicity, and outside-in flow):\n"
        '  "visual_bible": {\n'
        '    "hero_object": "only include a foreign object if the topic literally involves one (e.g. swallowed gum or coin); otherwise leave empty string",\n'
        '    "tissue_palette": "healthy rose-coral translucent tissue with fine wet specular sheen",\n'
        '    "fluid_or_accent": "warm translucent amber stomach acid with micro-bubbles",\n'
        '    "studio_lighting": "bright daylight softbox key light, crisp white rim light, sky-blue blueprint backdrop"\n'
        "  },\n"
        '  Shot 1 (Intact exterior): "When you swallow chewing gum, it doesn\'t actually stay inside you for seven years."\n'
        '  Shot 2 (Skin/cutaway peel): "The second it hits your stomach, strong acid tears the sugar right off..."\n'
        '  Shot 3 (Extreme macro): "but the rubbery base? Your stomach simply can\'t melt it."\n'
        '  Shot 4 (Interior tracking): "So your gut squeezes it forward in tight waves—just like tough food."\n'
        '  Shot 5 (Wide overview): "Within three days, it exits your body completely intact."\n'
        '  Shot 6 (Tight payoff): "Unless you swallow huge piles at once, one piece barely slows you down."\n\n'
        "SCRIPT RULES:\n"
        "- MUST speak directly to the viewer in 2nd person ('you', 'your') in almost every line.\n"
        "- Drop straight into the physical action in Shot 1 (NO 'Ever heard', 'Did you know', 'Have you ever', 'Let's see', 'Today').\n"
        "- ZERO dry jargon without plain English (BANNED standalone terms: duodenum, chyme, bolus, peristaltic, "
        "sphenopalatine, borborygmi, upper esophageal sphincter, epithelial). Say 'muscle waves', 'upper gut', 'stomach lining'.\n"
        "- 9-16 words per scene, punchy active verbs, crisp pacing.\n"
        "- Final line: punchy reveal/loop. NO 'Next time...', NO 'Like and subscribe'.\n"
        "- Stay strictly faithful to verified facts (no fearmongering or cure claims).\n\n"
        "6-SHOT FILM GRAMMAR (strictly match `shot_type` AND `visual_prompt` to narration):\n"
        "1. establishing cutaway (hero object enters body)\n"
        "2. medium cross-section (reaction/process starts)\n"
        "3. extreme macro close-up (the core twist/conflict)\n"
        "4. interior tracking view (muscle/fluid/nerve mechanism)\n"
        "5. wide anatomical overview (full path/scale)\n"
        "6. tight payoff close-up (final reveal, loop-friendly)\n"
        "Visual prompts must describe PURE physical 3D organ anatomy only (smooth J-shaped stomach pouch—never segmented, "
        "never colon-shaped—clean muscular tubes, wet glossy tissue). "
        "BANNED words in visual_prompt: cartoon, wrapper, bubble, calendar, clock, timer, arrow, number, letter, "
        "text, label, split-screen, juxtaposed, icon, emoji, wink, time-lapse, cubes.\n\n"
        "Return STRICT JSON ONLY with keys:\n"
        "  title (include #Shorts), description (short + disclaimer + #Shorts), tags (6 strings),\n"
        "  visual_bible ({hero_object, tissue_palette, fluid_or_accent, studio_lighting}),\n"
        "  scenes: list of 6 objects each with {shot_type, narration, emphasis_words, vocal_direction, visual_prompt, camera_motion}\n"
        "  - emphasis_words: 1-3 EXACT verbatim high-impact words/short phrases from narration (no filler words).\n"
        "  - vocal_direction: one of excited, fast paced, building intensity, punchy, curious, dramatic, urgent, intrigued.\n"
        "  - camera_motion: one of zoom_in, zoom_out, pan_up, pan_down, punch_in."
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
        "Create the cohesive visual_bible and 6-scene AV screenplay now."
    )

    last_err: Exception | None = None
    provider = ""
    script: dict[str, Any] = {}
    for attempt in range(3):
        try:
            provider, raw = call_llm(system_prompt, user_prompt)
            script = extract_json_object(raw)
            scenes = script.get("scenes", [])
            if not isinstance(scenes, list) or len(scenes) < 3:
                raise ValueError(f"LLM returned invalid scenes list: {scenes!r}")
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[warn] Script JSON parse/validation attempt {attempt + 1}/3 failed: {exc}")
    else:
        raise RuntimeError(f"Script generation failed after 3 attempts: {last_err}")

    # Fact-check + anti-jargon + anatomy visual director pass
    script = fact_check_script(script, topic_entry.get("verified_facts", []))

    vb = script.get("visual_bible") or {}
    if not isinstance(vb, dict):
        vb = {}
    script["visual_bible"] = {
        "hero_object": str(vb.get("hero_object", "")).strip(),
        "tissue_palette": str(vb.get("tissue_palette", "healthy rose-coral translucent tissue")).strip(),
        "fluid_or_accent": str(vb.get("fluid_or_accent", "subtle warm translucent fluid highlights")).strip(),
        "studio_lighting": str(
            vb.get("studio_lighting", "warm softbox key light, crisp cool rim light, dark charcoal-slate backdrop")
        ).strip(),
    }

    for i, sc in enumerate(script["scenes"]):
        if sc.get("camera_motion") not in CAMERA_MOTIONS:
            sc["camera_motion"] = CAMERA_MOTIONS[i % len(CAMERA_MOTIONS)]
        if not isinstance(sc.get("emphasis_words"), list):
            sc["emphasis_words"] = []
        if not sc.get("vocal_direction"):
            sc["vocal_direction"] = "dramatic" if i == 0 else "authoritative"
        # Strip any accidental forbidden visual buzzwords
        vp = str(sc.get("visual_prompt", ""))
        vp = re.sub(
            r"\b(cartoon|thought bubble|speech bubble|bubble|calendar|clock|timer|split-screen|juxtaposed|wink|emoji|arrow|arrows|label|labels|text|numbers|icon|icons|time-lapse|cubes)\b",
            "",
            vp,
            flags=re.IGNORECASE,
        )
        sc["visual_prompt"] = re.sub(r"\s{2,}", " ", vp).strip(" ,.")

    script["provider"] = provider
    return script


def fact_check_script(script: dict[str, Any], verified_facts: list[str]) -> dict[str, Any]:
    system_prompt = (
        "You are a Zack D. Films script editor, medical fact-checker, AND 3D anatomical director. Review the JSON:\n"
        "1. Medical accuracy: fix any wrong, exaggerated, or unsafe claim against the verified facts.\n"
        "2. Anti-jargon polish: rewrite ANY stiff textbook words (like 'duodenum', 'chyme', 'bolus', 'peristaltic waves', "
        "'upper esophageal sphincter', 'epithelial cells', 'borborygmi') into vivid, plain spoken English a 12-year-old grasps instantly.\n"
        "3. Visual accuracy & continuity: rewrite ANY `visual_prompt` that describes split-screens, juxtaposition, cartoons, "
        "text/numbers/clocks/calendars/bubbles/arrows/cubes, or inaccurate organ geometry (e.g. specify a smooth pouch-shaped J-curve "
        "for the human stomach, NOT segmented tubes) so every frame depicts ONE anatomically accurate 3D cutaway matching its narration.\n"
        "4. Ensure each scene's `emphasis_words` are 1-3 EXACT verbatim words/short phrases copied straight from that scene's FINAL `narration`.\n"
        "Return STRICT JSON ONLY with the exact same schema."
    )
    facts_text = "- " + "\n- ".join(verified_facts) if verified_facts else "(Use established medical consensus.)"
    user_prompt = (
        f"Verified facts:\n{facts_text}\n\n"
        "Draft JSON:\n"
        + json.dumps(script, ensure_ascii=False)
    )
    try:
        _, raw = call_llm(system_prompt, user_prompt)
        checked = extract_json_object(raw)
        if isinstance(checked.get("scenes"), list) and len(checked["scenes"]) == len(script["scenes"]):
            if not checked.get("visual_bible") and script.get("visual_bible"):
                checked["visual_bible"] = script["visual_bible"]
            return checked
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Fact-check/anatomy review skipped due to error: {exc}")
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

    model = os.getenv("POLLINATIONS_IMAGE_MODEL", "flux").strip() or "flux"
    url = f"https://gen.pollinations.ai/image/{quote(prompt)}"
    params = {"model": model, "width": 768, "height": 1344, "seed": seed, "nologo": "true"}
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


def build_scene_prompt(visual_prompt: str, visual_bible: dict[str, str] | None = None) -> str:
    vb = visual_bible or {}
    parts = [STYLE_PREFIX.strip()]
    if vb.get("tissue_palette"):
        parts.append(f"Consistent organ material: {vb['tissue_palette']}.")
    if vb.get("fluid_or_accent"):
        parts.append(f"Consistent fluid/accent: {vb['fluid_or_accent']}.")
    if vb.get("studio_lighting"):
        parts.append(f"Consistent lighting: {vb['studio_lighting']}.")
    if vb.get("hero_object"):
        parts.append(f"Consistent hero subject (when visible): {vb['hero_object']}.")
    parts.append(f"Scene: {visual_prompt.strip()}")
    return " ".join(parts)


def qa_check_image_groq(img_path: Path, narration: str, visual_prompt: str) -> dict[str, Any] | None:
    """Use Groq's free vision model (qwen/qwen3.8-27b) to score anatomical accuracy & artifacts."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    vision_model = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b").strip()
    try:
        import io

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            im.thumbnail((512, 910), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=80)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        qa_prompt = (
            "Rate this 3D medical cutaway image for a Zack D. Films-style YouTube Short.\n"
            f"Narration: {narration}\n"
            f"Intended visual: {visual_prompt}\n"
            "Score 1-10 STRICTLY on:\n"
            "- Anatomical accuracy (real organ shape — e.g. stomach is smooth J-shaped pouch, NOT segmented colon)\n"
            "- Visual match to narration & single clean subject\n"
            "- Zero text, letters, numbers, bubbles, clocks, split-screens, or weird blobs\n"
            "Return STRICT JSON ONLY: {\"score\": <1-10 int>, \"issues\": \"<short>\", \"fix_prompt\": \"<improved single-subject 3D anatomy prompt>\"}"
        )
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": vision_model,
                "temperature": 0.2,
                "max_tokens": 350,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": qa_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
            },
            timeout=45,
        )
        if not resp.ok:
            print(f"[warn] Vision QA HTTP {resp.status_code} ({vision_model}): {resp.text[:180]}")
            return None
        raw = resp.json()["choices"][0]["message"]["content"]
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        result = extract_json_object(raw)
        score = int(result.get("score", 8))
        return {
            "score": max(1, min(10, score)),
            "issues": str(result.get("issues", "")).strip(),
            "fix_prompt": str(result.get("fix_prompt", "")).strip(),
        }
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Vision QA skipped: {exc}")
        return None


def _call_image_providers(full_prompt: str, out_path: Path, seed: int, scene_idx: int) -> str | None:
    try:
        if generate_image_cloudflare(full_prompt, out_path):
            normalize_to_vertical(out_path)
            return "cloudflare"
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Cloudflare image generation failed (scene {scene_idx + 1}): {exc}")

    try:
        if generate_image_pollinations(full_prompt, out_path, seed=seed):
            normalize_to_vertical(out_path)
            return "pollinations"
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Pollinations image generation failed (scene {scene_idx + 1}): {exc}")
    return None


def generate_keyframe(
    scene_idx: int,
    total: int,
    visual_prompt: str,
    out_path: Path,
    mock: bool,
    visual_bible: dict[str, str] | None = None,
    narration: str = "",
) -> tuple[str, dict[str, Any] | None]:
    if mock:
        render_mock_keyframe(scene_idx, total, visual_prompt, out_path)
        return "mock", {"score": 10, "issues": "mock", "retried": False}

    full_prompt = build_scene_prompt(visual_prompt, visual_bible)
    provider = _call_image_providers(full_prompt, out_path, seed=1000 + scene_idx, scene_idx=scene_idx)
    if not provider:
        print(f"[warn] Falling back to stylized mock keyframe for scene {scene_idx + 1}")
        render_mock_keyframe(scene_idx, total, visual_prompt, out_path)
        return "mock-fallback", None

    qa_enabled = os.getenv("ENABLE_VISION_QA", "true").strip().lower() in ("1", "true", "yes")
    if not qa_enabled:
        return provider, None

    qa1 = qa_check_image_groq(out_path, narration, visual_prompt)
    if not qa1:
        return provider, None

    print(f"[qa] Scene {scene_idx + 1}: score {qa1['score']}/10 — {qa1['issues'] or 'ok'}")
    qa1["retried"] = False

    # Retry once if score < 7 and QA suggested a concrete rewrite
    if qa1["score"] < 7 and qa1["fix_prompt"]:
        retry_path = out_path.with_suffix(".retry.png")
        retry_prompt = build_scene_prompt(qa1["fix_prompt"], visual_bible)
        retry_provider = _call_image_providers(
            retry_prompt, retry_path, seed=2200 + scene_idx, scene_idx=scene_idx
        )
        if retry_provider and retry_path.exists():
            qa2 = qa_check_image_groq(retry_path, narration, qa1["fix_prompt"])
            if qa2:
                print(f"[qa] Scene {scene_idx + 1} retry: score {qa2['score']}/10 — {qa2['issues'] or 'ok'}")
                if qa2["score"] >= qa1["score"]:
                    retry_path.replace(out_path)
                    qa2["retried"] = True
                    return retry_provider, qa2
            retry_path.unlink(missing_ok=True)
            qa1["retried"] = True
    return provider, qa1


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


def _split_for_orpheus(text: str, max_chars: int = 185) -> list[str]:
    """Orpheus accepts max 200 chars per request; split cleanly at sentence/clause boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return [cleaned]
    parts = re.split(r"(?<=[.!?—])\s+", cleaned)
    chunks: list[str] = []
    cur = ""
    for p in parts:
        candidate = f"{cur} {p}".strip() if cur else p
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                chunks.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                # Hard-split very long clause by words
                words = p.split()
                buf = ""
                for w in words:
                    cand_w = f"{buf} {w}".strip() if buf else w
                    if len(cand_w) <= max_chars:
                        buf = cand_w
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = w
                cur = buf
    if cur:
        chunks.append(cur)
    return chunks


def _build_voice_lift_filter() -> str:
    """Clean FFmpeg pitch + pace lift keeping natural male timbre (~160-175 Hz energetic delivery)."""
    pitch = float(os.getenv("VOICE_PITCH_FACTOR", "1.14").strip() or "1.14")
    tempo = float(os.getenv("VOICE_TEMPO", "1.06").strip() or "1.06")
    pitch = max(0.85, min(1.25, pitch))
    tempo = max(0.85, min(1.30, tempo))
    parts = ["aresample=44100"]
    if abs(pitch - 1.0) > 0.005:
        parts.append(f"asetrate={int(round(44100 * pitch))}")
        parts.append("aresample=44100")
    atempo_val = tempo / pitch
    if abs(atempo_val - 1.0) > 0.005:
        atempo_val = max(0.5, min(2.0, atempo_val))
        parts.append(f"atempo={atempo_val:.4f}")
    # Slight vocal presence brightness (cuts muddy sub-bass, lifts articulation)
    parts.extend(
        [
            "highpass=f=90",
            "equalizer=f=3200:t=q:w=1.2:g=2.5",
            "equalizer=f=5500:t=q:w=1.5:g=1.5",
        ]
    )
    return ",".join(parts)


def _groq_orpheus_tts(text: str, audio_path: Path, vocal_direction: str = "") -> list[dict[str, Any]]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    voice = os.getenv("ORPHEUS_VOICE", "daniel").strip() or "daniel"
    direction = re.sub(r"[\[\]]", "", (vocal_direction or "")).strip() or "excited"
    segments = _split_for_orpheus(text, max_chars=170 if direction else 190)
    voice_af = _build_voice_lift_filter()

    wav_parts: list[Path] = []
    try:
        for idx, seg in enumerate(segments):
            prompt_input = f"[{direction}] {seg}" if (direction and idx == 0) else seg
            if len(prompt_input) > 200:
                prompt_input = seg[:200]
            resp = requests.post(
                "https://api.groq.com/openai/v1/audio/speech",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "canopylabs/orpheus-v1-english",
                    "input": prompt_input,
                    "voice": voice,
                    "response_format": "wav",
                },
                timeout=60,
            )
            if not resp.ok:
                raise RuntimeError(f"Orpheus HTTP {resp.status_code}: {resp.text[:250]}")
            part_path = audio_path.parent / f"{audio_path.stem}_part{idx}.wav"
            part_path.write_bytes(resp.content)
            wav_parts.append(part_path)

        # Apply pitch/tempo lift BEFORE Whisper transcription so captions lock 100% verbatim!
        if len(wav_parts) == 1:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(wav_parts[0]),
                    "-af",
                    voice_af,
                    "-c:a",
                    "libmp3lame",
                    "-q:a",
                    "2",
                    str(audio_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        else:
            concat_txt = audio_path.parent / f"{audio_path.stem}_concat.txt"
            concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in wav_parts) + "\n", encoding="utf-8")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_txt),
                    "-af",
                    voice_af,
                    "-c:a",
                    "libmp3lame",
                    "-q:a",
                    "2",
                    str(audio_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            concat_txt.unlink(missing_ok=True)
    finally:
        for p in wav_parts:
            p.unlink(missing_ok=True)

    # Extract exact word-level timestamps using Groq Whisper (free tier)
    try:
        with audio_path.open("rb") as af:
            tr = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": (audio_path.name, af, "audio/mpeg")},
                data=[
                    ("model", "whisper-large-v3-turbo"),
                    ("response_format", "verbose_json"),
                    ("timestamp_granularities[]", "word"),
                    ("language", "en"),
                ],
                timeout=60,
            )
        if not tr.ok:
            raise RuntimeError(f"Whisper HTTP {tr.status_code}: {tr.text[:250]}")
        wdata = tr.json().get("words") or []
        words = [
            {
                "text": str(w.get("word", "")).strip(),
                "start": float(w.get("start", 0.0)),
                "end": max(float(w.get("end", 0.0)), float(w.get("start", 0.0)) + 0.05),
            }
            for w in wdata
            if str(w.get("word", "")).strip()
        ]
        if words:
            return words
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Groq Whisper timestamps unavailable ({exc}); using proportional timing.")
    return []


_ORPHEUS_DISABLED = False


def synthesize_tts(text: str, audio_path: Path, vocal_direction: str = "") -> tuple[list[dict[str, Any]], str]:
    global _ORPHEUS_DISABLED
    engine = os.getenv("TTS_ENGINE", "auto").strip().lower()
    if engine in ("auto", "orpheus") and not _ORPHEUS_DISABLED and os.getenv("GROQ_API_KEY", "").strip():
        try:
            words = _groq_orpheus_tts(text, audio_path, vocal_direction=vocal_direction)
            return words, f"groq:orpheus-v1-english:{os.getenv('ORPHEUS_VOICE', 'daniel').strip() or 'daniel'}"
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "requires terms acceptance" in msg:
                _ORPHEUS_DISABLED = True
                print(
                    "[warn] Groq Orpheus requires one-time terms acceptance at "
                    "https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english "
                    "— using edge-tts for the rest of this run."
                )
            else:
                print(f"[warn] Groq Orpheus TTS failed ({exc}); falling back to edge-tts.")

    primary_voice = os.getenv("TTS_VOICE", "en-US-AndrewMultilingualNeural").strip()
    rate = os.getenv("TTS_RATE", "+15%").strip()
    pitch = os.getenv("TTS_PITCH", "+18Hz").strip()
    voices = list(
        dict.fromkeys(
            [primary_voice, "en-US-AndrewNeural", "en-US-BrianNeural", "en-US-GuyNeural", "en-US-ChristopherNeural"]
        )
    )
    last_exc: Exception | None = None
    for v in voices:
        for attempt in range(2):
            try:
                words = asyncio.run(_synthesize_scene_tts(text, audio_path, v, rate, pitch))
                return words, f"edge-tts:{v}"
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                print(f"[warn] edge-tts ({v}, attempt {attempt + 1}) failed: {exc}")
                import time

                time.sleep(1.2)
    raise RuntimeError(f"All TTS attempts failed: {last_exc}")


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


def _norm_token(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _mark_emphasis_indices(words: list[dict[str, Any]], emphasis_phrases: list[str]) -> set[int]:
    """Return word indices matching the scene's important emphasis_words phrases."""
    stopwords = {
        "the", "and", "for", "that", "this", "with", "from", "your", "into", "over",
        "just", "only", "when", "then", "they", "them", "have", "been", "will", "would",
        "could", "should", "what", "about", "like", "very", "more", "some", "there", "their",
        "but", "not", "are", "was", "were", "can", "has", "had", "you", "our", "out",
    }
    norm_words = [_norm_token(w["text"]) for w in words]
    marked: set[int] = set()

    for phrase in emphasis_phrases or []:
        p_tokens = [_norm_token(tok) for tok in str(phrase).split() if _norm_token(tok)]
        if not p_tokens:
            continue
        plen = len(p_tokens)
        matched_exact = False
        for i in range(0, len(norm_words) - plen + 1):
            if norm_words[i : i + plen] == p_tokens:
                marked.update(range(i, i + plen))
                matched_exact = True
        # Handle slight LLM wording mismatch (e.g. "rubbery base" vs "rubbery gum base")
        if not matched_exact and plen > 1:
            key_tokens = {t for t in p_tokens if len(t) >= 3 and t not in stopwords}
            for i, nw in enumerate(norm_words):
                if nw in key_tokens:
                    marked.add(i)

    # Smart fallback if LLM omitted emphasis_words for this scene:
    # highlight up to 2 highest-signal non-filler content words.
    if not marked and norm_words:
        candidates = [
            (len(nw) + (4 if any(c.isdigit() for c in nw) else 0), idx)
            for idx, nw in enumerate(norm_words)
            if len(nw) >= 4 and nw not in stopwords
        ]
        for _, idx in sorted(candidates, reverse=True)[:2]:
            marked.add(idx)
    return marked


def build_ass_subtitles(
    scene_word_groups: list[dict[str, Any]], ass_path: Path, words_per_chunk: int = 3
) -> None:
    """Build crisp Shorts captions where ONLY important key words glow bold yellow."""
    header = """[Script Info]
Title: ZackD Style Health Short Captions
ScriptType: v4.00+
WrapStyle: 0
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,64,&H00FFFFFF,&H0000E6FF,&H00000000,&H80000000,-1,0,0,0,100,100,0.5,0,1,5,2,2,80,80,430,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    for group in scene_word_groups:
        words = group["words"]
        emph_indices = _mark_emphasis_indices(words, group.get("emphasis_words", []))

        for i in range(0, len(words), words_per_chunk):
            chunk = words[i : i + words_per_chunk]
            next_chunk_start = words[i + words_per_chunk]["start"] if i + words_per_chunk < len(words) else None
            for active_offset, active_word in enumerate(chunk):
                ev_start = active_word["start"]
                if active_offset + 1 < len(chunk):
                    ev_end = chunk[active_offset + 1]["start"]
                else:
                    ev_end = active_word["end"]
                    if next_chunk_start is not None:
                        ev_end = min(ev_end, next_chunk_start)
                ev_end = max(ev_end, ev_start + 0.04)

                rendered_parts = []
                for j, w in enumerate(chunk):
                    global_idx = i + j
                    clean = escape_ass_text(w["text"])
                    is_emph = global_idx in emph_indices
                    if is_emph and j == active_offset:
                        # Punchy yellow pop right as the important word is stressed
                        rendered_parts.append(r"{\c&H0000E6FF&\fscx116\fscy116}" + clean + r"{\r}")
                    elif is_emph:
                        # Keep important words bright yellow across their chunk
                        rendered_parts.append(r"{\c&H0000E6FF&}" + clean + r"{\r}")
                    elif j == active_offset:
                        # Subtle clean white scale pop for ordinary words
                        rendered_parts.append(r"{\fscx106\fscy106}" + clean + r"{\r}")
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
        f"eq=contrast=1.07:brightness=-0.02:saturation=1.08,"
        f"colorbalance=rs=-0.02:gs=-0.01:bs=0.03:rh=0.03:gh=0.01:bh=-0.02,"
        f"vignette=angle=PI/4.5,"
        f"format=yuv420p"
    )


def ensure_procedural_sfx(sfx_dir: Path) -> tuple[Path | None, Path | None]:
    """Generate clean, royalty-free ambient tension bed and cut whoosh using FFmpeg."""
    sfx_dir.mkdir(parents=True, exist_ok=True)
    drone = sfx_dir / "ambient_drone.wav"
    whoosh = sfx_dir / "whoosh.wav"

    try:
        if not drone.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "aevalsrc=0.14*sin(2*PI*55*t)+0.08*sin(2*PI*82.41*t)+0.05*sin(2*PI*110.2*t):s=44100:d=12",
                    "-af",
                    "lowpass=f=240,aecho=0.8:0.7:120:0.35,afade=t=in:st=0:d=1.5,afade=t=out:st=10.5:d=1.5",
                    str(drone),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        if not whoosh.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "anoisesrc=color=pink:r=44100:d=0.22:a=0.45",
                    "-af",
                    "bandpass=f=650:width_type=o:w=2.0,afade=t=in:st=0:d=0.05,afade=t=out:st=0.09:d=0.13",
                    str(whoosh),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        return drone, whoosh
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Procedural SFX generation skipped: {exc}")
        return None, None


def resolve_blender_topic_id(topic_entry: dict[str, Any]) -> str | None:
    """Resolve a topic entry to an exact or keyword-matched key in assets/anatomy_catalog.json."""
    catalog_path = ASSETS_DIR / "anatomy_catalog.json"
    if not catalog_path.exists():
        return None
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    topics_map = catalog.get("topics", {})
    tid = str(topic_entry.get("id", "")).strip()
    if tid in topics_map:
        return tid
    hay = f"{topic_entry.get('id', '')} {topic_entry.get('topic', '')}".lower()
    for fb in catalog.get("keyword_fallbacks", []):
        if any(kw in hay for kw in fb.get("keywords", [])):
            target = fb.get("topic_id")
            if target in topics_map:
                return target
    return None


def run_blender_renderer(topic_id: str, run_dir: Path, num_scenes: int) -> bool:
    """Invoke headless Blender Cycles renderer for 100% accurate BodyParts3D anatomy."""
    import shutil

    blender_bin = shutil.which("blender")
    script_path = ROOT_DIR / "scripts" / "render_blender.py"
    if not blender_bin or not script_path.exists():
        print("[warn] Blender binary or scripts/render_blender.py unavailable; falling back to AI keyframes.")
        return False

    width = int(os.getenv("BLENDER_WIDTH", str(WIDTH)))
    height = int(os.getenv("BLENDER_HEIGHT", str(HEIGHT)))
    samples = int(os.getenv("BLENDER_SAMPLES", "24"))
    frames_per_scene = max(1, int(os.getenv("BLENDER_FRAMES_PER_SCENE", "1")))
    style = os.getenv("BLENDER_STYLE", "zackd").strip() or "zackd"
    continuous = os.getenv("BLENDER_CONTINUOUS", "false").strip().lower() in ("1", "true", "yes")
    total_frames = max(60, int(os.getenv("BLENDER_TOTAL_FRAMES", "750")))

    cmd = [
        blender_bin,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(script_path),
        "--",
        "--topic-id",
        topic_id,
        "--output-dir",
        str(run_dir),
        "--num-scenes",
        str(num_scenes),
        "--width",
        str(width),
        "--height",
        str(height),
        "--samples",
        str(samples),
        "--frames-per-scene",
        str(frames_per_scene),
        "--style",
        style,
    ]
    if continuous:
        cmd.extend(["--continuous", "--total-frames", str(total_frames)])
    print(
        f"[blender] Rendering real 3D anatomy for '{topic_id}' "
        f"({width}x{height}, {samples} samples, style={style}, continuous={continuous})..."
    )
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tail = (res.stdout + "\n" + res.stderr)[-1200:]
        print(f"[warn] Blender render failed (rc={res.returncode}):\n{tail}")
        return False
    for line in res.stdout.splitlines():
        if line.startswith("[blender]"):
            print(line)
    has_out = (run_dir / "scene_00.png").exists() or (run_dir / "continuous_frames" / "frame_0000.png").exists()
    if not has_out:
        tail = (res.stdout + "\n" + res.stderr)[-800:]
        print(f"[warn] Blender exited 0 but produced no frames:\n{tail}")
        return False
    return True


def render_scene_clip(
    image_path: Path,
    audio_path: Path,
    clip_path: Path,
    motion: str,
    duration: float,
    frames_dir: Path | None = None,
    denoise_cycles: bool = False,
) -> None:
    padded_dur = duration + 0.14
    frames = int(math.ceil(padded_dur * FPS))
    audio_af = (
        "highpass=f=85,"
        "equalizer=f=180:t=q:w=1.0:g=1.2,"
        "equalizer=f=3200:t=q:w=1.2:g=2.8,"
        "acompressor=threshold=-16dB:ratio=4:attack=6:release=80,"
        "loudnorm=I=-12.5:TP=-1.0:LRA=2.2,"
        f"apad=whole_dur={padded_dur:.3f}"
    )

    seq_frames = sorted(frames_dir.glob("frame_*.png")) if (frames_dir and frames_dir.exists()) else []
    if len(seq_frames) >= 2:
        # True multi-frame 3D Blender animation stretched cleanly to narration duration
        src_fps = max(1.0, len(seq_frames) / padded_dur)
        vf = (
            f"hqdn3d=1.2:1.2:2.0:2.0,"
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={WIDTH}:{HEIGHT},"
            f"fps={FPS},"
            f"eq=contrast=1.06:brightness=-0.01:saturation=1.08,"
            f"vignette=angle=PI/4.5,"
            f"format=yuv420p"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            f"{src_fps:.4f}",
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-i",
            str(audio_path),
            "-vf",
            vf,
            "-af",
            audio_af,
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
    else:
        vf = zoompan_filter(motion, frames)
        if denoise_cycles:
            vf = "hqdn3d=1.3:1.3:2.0:2.0," + vf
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
            audio_af,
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
    cut_times_ms: list[int] | None = None,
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

    drone_sfx, whoosh_sfx = ensure_procedural_sfx(ASSETS_DIR / "sfx")
    bed_path = bgm_path if (bgm_path and bgm_path.exists()) else drone_sfx
    bed_volume = 0.09 if (bgm_path and bgm_path.exists()) else 0.06
    cuts = [int(ms) for ms in (cut_times_ms or []) if ms > 0]

    inputs = ["-i", str(merged_path)]
    filter_parts = [f"[0:v]subtitles='{escaped_ass}'[v]"]
    mix_labels = ["[0:a]"]
    next_idx = 1

    if bed_path and bed_path.exists():
        inputs.extend(["-stream_loop", "-1", "-i", str(bed_path)])
        filter_parts.append(f"[{next_idx}:a]volume={bed_volume},aloop=loop=-1:size=2e+09[bg]")
        mix_labels.append("[bg]")
        next_idx += 1

    if whoosh_sfx and whoosh_sfx.exists() and cuts:
        inputs.extend(["-i", str(whoosh_sfx)])
        whoosh_idx = next_idx
        if len(cuts) == 1:
            filter_parts.append(f"[{whoosh_idx}:a]volume=0.14,adelay={cuts[0]}|{cuts[0]}[w0]")
            mix_labels.append("[w0]")
        else:
            split_tags = "".join(f"[ws{k}]" for k in range(len(cuts)))
            filter_parts.append(f"[{whoosh_idx}:a]asplit={len(cuts)}{split_tags}")
            for k, ms in enumerate(cuts):
                filter_parts.append(f"[ws{k}]volume=0.14,adelay={ms}|{ms}[w{k}]")
                mix_labels.append(f"[w{k}]")

    if len(mix_labels) == 1:
        cmd = [
            "ffmpeg",
            "-y",
            *inputs,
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
    else:
        filter_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=2:normalize=0[a]"
        )
        cmd = [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts),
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

    visual_bible = script.get("visual_bible", {})
    visual_engine = os.getenv("VISUAL_ENGINE", "blender").strip().lower()
    blender_topic_id = None
    blender_ok = False
    continuous_dir = run_dir / "continuous_frames"
    pre_rendered_cont = continuous_dir.exists() and len(list(continuous_dir.glob("frame_*.png"))) >= 10
    if pre_rendered_cont:
        blender_topic_id = resolve_blender_topic_id(topic_entry) or run_slug
        blender_ok = True
    elif not args.mock and visual_engine in ("blender", "auto"):
        blender_topic_id = resolve_blender_topic_id(topic_entry)
        if blender_topic_id:
            blender_ok = run_blender_renderer(blender_topic_id, run_dir, len(script["scenes"]))

    continuous_dir = run_dir / "continuous_frames"
    continuous_frames = sorted(continuous_dir.glob("frame_*.png")) if continuous_dir.exists() else []
    has_continuous = blender_ok and len(continuous_frames) >= 10

    clip_paths: list[Path] = []
    aud_paths: list[Path] = []
    scene_word_groups: list[dict[str, Any]] = []
    cut_times_ms: list[int] = []
    cumulative_offset = 0.0
    image_providers: list[str] = []
    tts_providers: list[str] = []
    qa_scores: list[dict[str, Any] | None] = []
    used_bodyparts3d = False

    for i, scene in enumerate(script["scenes"]):
        img_path = run_dir / f"scene_{i:02d}.png"
        frames_dir = run_dir / f"scene_{i:02d}_frames"
        aud_path = run_dir / f"scene_{i:02d}.mp3"
        clip_path = run_dir / f"scene_{i:02d}.mp4"

        if i > 0 and not has_continuous:
            cut_times_ms.append(max(0, int((cumulative_offset - 0.06) * 1000)))

        print(f"[3/5] Scene {i + 1}/{len(script['scenes'])}: generating energetic voiceover + 3D visual...")
        scene_words, tts_src = synthesize_tts(
            scene["narration"],
            aud_path,
            vocal_direction=str(scene.get("vocal_direction", "")),
        )
        tts_providers.append(tts_src)
        scene_dur = get_audio_duration(aud_path)
        if not scene_words:
            scene_words = make_fallback_words(scene["narration"], scene_dur)

        has_blender_seq = frames_dir.exists() and len(list(frames_dir.glob("frame_*.png"))) >= 2
        has_blender_img = blender_ok and img_path.exists()
        if has_continuous or (blender_ok and (has_blender_seq or has_blender_img)):
            img_src = f"blender:bodyparts3d:{blender_topic_id}"
            qa_info = {"score": 10, "issues": "verified BodyParts3D geometry", "retried": False}
            used_bodyparts3d = True
        else:
            img_src, qa_info = generate_keyframe(
                i,
                len(script["scenes"]),
                scene["visual_prompt"],
                img_path,
                mock=args.mock,
                visual_bible=visual_bible,
                narration=scene["narration"],
            )
        image_providers.append(img_src)
        qa_scores.append(qa_info)

        scene_word_groups.append(
            {
                "emphasis_words": scene.get("emphasis_words", []),
                "words": [
                    {
                        "text": w["text"],
                        "start": cumulative_offset + w["start"],
                        "end": cumulative_offset + w["end"],
                    }
                    for w in scene_words
                ],
            }
        )

        # Pad each narration segment to scene_dur + 0.14s for clean pacing
        padded_aud = run_dir / f"scene_{i:02d}_pad.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(aud_path),
                "-af",
                (
                    "highpass=f=85,"
                    "equalizer=f=180:t=q:w=1.0:g=1.2,"
                    "equalizer=f=3200:t=q:w=1.2:g=2.8,"
                    "acompressor=threshold=-16dB:ratio=4:attack=6:release=80,"
                    "loudnorm=I=-12.5:TP=-1.0:LRA=2.2,"
                    f"apad=whole_dur={scene_dur + 0.14:.3f}"
                ),
                "-t",
                f"{scene_dur + 0.14:.3f}",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(padded_aud),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        aud_paths.append(padded_aud)

        if not has_continuous:
            render_scene_clip(
                img_path,
                aud_path,
                clip_path,
                scene["camera_motion"],
                scene_dur,
                frames_dir=frames_dir if has_blender_seq else None,
                denoise_cycles=used_bodyparts3d and blender_ok,
            )
            clip_paths.append(clip_path)
        cumulative_offset += scene_dur + 0.14

    if has_continuous:
        full_aud = run_dir / "full_narration.wav"
        aud_concat = run_dir / "aud_concat.txt"
        aud_concat.write_text("\n".join(f"file '{p.resolve()}'" for p in aud_paths) + "\n", encoding="utf-8")
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(aud_concat), "-c", "copy", str(full_aud)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        aud_concat.unlink(missing_ok=True)
        cont_clip = run_dir / "continuous_clip.mp4"
        src_fps = max(1.0, len(continuous_frames) / max(1.0, cumulative_offset))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                f"{src_fps:.4f}",
                "-i",
                str(continuous_dir / "frame_%04d.png"),
                "-i",
                str(full_aud),
                "-vf",
                f"hqdn3d=1.2:1.2:2.0:2.0,scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},fps={FPS},format=yuv420p",
                "-t",
                f"{cumulative_offset:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(cont_clip),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        clip_paths = [cont_clip]

    ass_path = run_dir / "captions.ass"
    print("[4/5] Building emphasis captions + SFX + assembling final 1080x1920 MP4...")
    build_ass_subtitles(scene_word_groups, ass_path)

    bgm_file = ASSETS_DIR / "bgm.mp3"
    final_path = run_dir / "final.mp4"
    assemble_final_video(
        clip_paths,
        ass_path,
        final_path,
        bgm_file if bgm_file.exists() else None,
        cut_times_ms=cut_times_ms,
    )

    description = script["description"]
    if used_bodyparts3d and "BodyParts3D" not in description:
        description = (
            description.rstrip()
            + "\n\n3D anatomy meshes: BodyParts3D, © The Database Center for Life Science (CC BY 4.0)."
        )

    metadata = {
        "slug": run_slug,
        "topic": topic_entry["topic"],
        "title": script["title"],
        "description": description,
        "tags": script.get("tags", []),
        "duration_seconds": round(cumulative_offset, 2),
        "llm_provider": script["provider"],
        "tts_providers": tts_providers,
        "image_providers": image_providers,
        "visual_engine": visual_engine,
        "blender_topic_id": blender_topic_id if used_bodyparts3d else None,
        "visual_bible": visual_bible,
        "qa_scores": qa_scores,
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
