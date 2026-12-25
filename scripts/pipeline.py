import asyncio
import html
import json
import os
import random
import subprocess
import textwrap
import time
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)

TRUSTED_MEDICAL_SOURCES = [
    "CDC",
    "WHO",
    "NIH",
    "NHS",
    "Merck Manual",
    "Peer-reviewed medical journals",
]


def log(message):
    print(f"[pipeline] {message}", flush=True)


def run(command, check=True):
    result = subprocess.run(command, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip())
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}")
    return result


def llm_chat(messages, temperature=0.7, max_tokens=2400):
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    candidates = []
    if openrouter_key:
        candidates.append({
            "url": "https://openrouter.ai/api/v1/chat/completions",
            "headers": {
                "Authorization": f"Bearer {openrouter_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": os.getenv("APP_URL", "https://github.com"),
            },
            "payload": {
                "model": os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        })
    if groq_key:
        candidates.append({
            "url": "https://api.groq.com/openai/v1/chat/completions",
            "headers": {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            "payload": {
                "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        })
    if gemini_key:
        candidates.append({
            "url": f"https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "headers": {"Authorization": f"Bearer {gemini_key}", "Content-Type": "application/json"},
            "payload": {
                "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        })

    last_error = None
    for candidate in candidates:
        try:
            response = requests.post(candidate["url"], headers=candidate["headers"],
                                     json=candidate["payload"], timeout=120)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            last_error = exc
            log(f"LLM candidate failed: {exc}")
    raise RuntimeError(f"No LLM provider succeeded. Configure OPENROUTER_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY. Last error: {last_error}")


def json_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)


def generate_topic():
    return os.getenv(
        "MEDICAL_TOPIC",
        random.choice([
            "How the heart pumps blood",
            "What happens during a migraine",
            "Why lungs exchange oxygen",
            "How the liver detoxifies blood",
            "What causes muscle cramps",
        ]),
    )


def generate_script(topic):
    prompt = f"""
Create a 45-second educational medical Short about: {topic}.
Use plain language, no diagnosis, and no unsupported medical claims.
Include an opening hook, 3-4 short visual scenes, and a responsible closing disclaimer.
Return strict JSON:
{{"title":"...", "hook":"...", "scenes":[{{"text":"...", "visual":"..."}}], "disclaimer":"..." }}
The visual field must describe a 3D medical cutaway with no text in the image.
"""
    result = llm_chat([
        {"role": "system", "content": "You are a medical science scriptwriter. Avoid personal medical advice and cite uncertainty honestly."},
        {"role": "user", "content": prompt},
    ])
    content = json_object(result)
    if not content.get("scenes"):
        raise RuntimeError("Generated script has no scenes")
    return content


def fact_check(script, topic):
    prompt = f"""
Fact-check this medical video script against these trusted topic sources:
{', '.join(TRUSTED_MEDICAL_SOURCES)}.
Script:
{json.dumps(script, ensure_ascii=False)}

Return strict JSON:
{{"safe":true|false,"issues":[],"source_notes":[],"revised_script":null}}
Set safe=false for diagnosis, harmful instructions, or unsupported claims.
If revisions are needed, provide revised_script in the same JSON shape.
Do not invent citations or claim direct source verification.
"""
    result = llm_chat([
        {"role": "system", "content": "You are a cautious medical fact-checker. Never diagnose or prescribe."},
        {"role": "user", "content": prompt},
    ], temperature=0.2)
    review = json_object(result)
    if not review.get("safe"):
        raise RuntimeError("Fact-check rejected script: " + "; ".join(review.get("issues", ["unknown issue"])))
    return review.get("revised_script") or script


def download_images(script):
    images = []
    seed = random.randint(1, 999999)
    for index, scene in enumerate(script["scenes"], start=1):
        prompt = (
            f"high-detail 3D medical cutaway, {scene['visual']}, accurate anatomy, "
            "cinematic dramatic lighting, vertical 9:16 composition, no text, no labels"
        )
        url = f"https://image.pollinations.ai/prompt/{quote(prompt)}?width=720&height=1280&nologo=true&model=flux&seed={seed + index}"
        path = OUTPUT / f"scene-{index}.jpg"
        response = requests.get(url, timeout=180)
        response.raise_for_status()
        path.write_bytes(response.content)
        images.append(path)
        log(f"Downloaded image {index}")
        time.sleep(1)
    return images


async def create_voice(script):
    import edge_tts

    parts = [script["hook"]] + [scene["text"] for scene in script["scenes"]] + [script["disclaimer"]]
    text = " ".join(parts)
    voice = os.getenv("EDGE_TTS_VOICE", "en-US-GuyNeural")
    audio_path = OUTPUT / "voice.mp3"
    communicate = edge_tts.Communicate(text, voice)
    segment_starts = []
    elapsed = 0.0
    word_count = 0
    for part in parts:
        segment_starts.append((elapsed, word_count))
        word_count += len(part.split())
        elapsed += len(part.split()) / 2.5

    await communicate.save(str(audio_path))
    return text, segment_starts, audio_path


def make_ass(script, segment_starts):
    parts = [script["hook"]] + [scene["text"] for scene in script["scenes"]] + [script["disclaimer"]]
    ass = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
[V4+ Styles]
Style: Default,Arial,50,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,3,1,2,10,10,10,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    durations = []
    for i, part in enumerate(parts):
        start = segment_starts[i][0]
        end = segment_starts[i + 1][0] if i + 1 < len(segment_starts) else start + max(3.0, len(part.split()) / 2.5)
        durations.append((start, end))
        wrapped = "\\N".join(textwrap.wrap(part, width=30))
        ass += f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,70,,{html.escape(wrapped)}\n"
    path = OUTPUT / "captions.ass"
    path.write_text(ass)
    return path


def ass_time(seconds):
    cs = int(round(seconds * 100))
    hours, remainder = divmod(cs, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def render_video(images, audio_path, ass_path, segment_starts):
    video_path = OUTPUT / "short.mp4"
    clips = []

    for index, image in enumerate(images):
        part_index = index + 1
        start = segment_starts[part_index][0]
        end = segment_starts[min(part_index + 1, len(segment_starts) - 1)][0]
        duration = max(4.0, end - start)
        clip = OUTPUT / f"clip-{index + 1}.mp4"
        frames = int(duration * 30)
        command = [
            "ffmpeg", "-y", "-loop", "1", "-i", str(image),
            "-vf", (
                f"scale=720:1280,crop=720:1280,"
                f"zoompan=z='min(zoom+0.00025*on,1.10)':"
                "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s=720x1280:fps=30"
            ),
            "-t", f"{duration:.3f}", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-an", str(clip),
        ]
        run(command)
        clips.append(clip)

    inputs = []
    for clip in clips:
        inputs.extend(["-i", str(clip)])
    inputs.extend(["-i", str(audio_path)])

    concat_inputs = "".join(f"[{i}:v]" for i in range(len(clips)))
    command = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex",
        f"{concat_inputs}concat=n={len(clips)}:v=1:a=0[v];"
        f"[v]subtitles={ass_path}[out]",
        "-map", "[out]", "-map", f"{len(clips)}:a",
        "-c:v", "libx264", "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p", "-shortest",
        "-movflags", "+faststart", str(video_path),
    ]
    run(command)
    return video_path


def upload_to_youtube(video_path, script):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    if not os.getenv("YOUTUBE_REFRESH_TOKEN"):
        log("YOUTUBE_REFRESH_TOKEN is not configured; skipping upload.")
        return None

    creds = Credentials(
        None,
        refresh_token=os.getenv("YOUTUBE_REFRESH_TOKEN"),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.getenv("YOUTUBE_CLIENT_ID"),
        client_secret=os.getenv("YOUTUBE_CLIENT_SECRET"),
    )
    creds.refresh(Request())
    youtube = build("youtube", "v3", credentials=creds)
    description = (
        "Educational medical animation. This video is for general information only "
        "and is not medical advice. Consult a qualified healthcare professional for personal concerns."
    )
    request = youtube.videos().insert(
        part="snippet,status",
        body={
            "snippet": {
                "title": script["title"][:100],
                "description": description,
                "categoryId": "27",
                "tags": ["medicine", "anatomy", "health", "education", "3d"],
            },
            "status": {
                "privacyStatus": os.getenv("YOUTUBE_PRIVACY", "private"),
                "selfDeclaredMadeForKids": False,
            },
        },
        media_body=MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True),
    )
    response = request.execute()
    log(f"Uploaded YouTube video: {response['id']}")
    return response["id"]


def main():
    topic = generate_topic()
    log(f"Generating topic: {topic}")
    script = generate_script(topic)
    (OUTPUT / "script.json").write_text(json.dumps(script, indent=2, ensure_ascii=False))
    script = fact_check(script, topic)
    log("Fact-check passed")

    images = download_images(script)
    text, segment_starts, audio_path = asyncio.run(create_voice(script))
    ass_path = make_ass(script, segment_starts)
    video_path = render_video(images, audio_path, ass_path, segment_starts)
    upload_to_youtube(video_path, script)
    log(f"Completed: {video_path}")


if __name__ == "__main__":
    main()
