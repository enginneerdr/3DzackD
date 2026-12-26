#!/usr/bin/env python3
"""Upload the generated Short to YouTube using YouTube Data API v3."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "output"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def get_youtube_service():
    client_id = os.getenv("YT_CLIENT_ID", "").strip()
    client_secret = os.getenv("YT_CLIENT_SECRET", "").strip()
    refresh_token = os.getenv("YT_REFRESH_TOKEN", "").strip()
    if not (client_id and client_secret and refresh_token):
        raise RuntimeError("Missing YT_CLIENT_ID, YT_CLIENT_SECRET, or YT_REFRESH_TOKEN.")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=SCOPES,
    )
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds)


def resolve_run_dir(run_dir_arg: str | None) -> Path:
    if run_dir_arg:
        return Path(run_dir_arg).resolve()
    latest = OUTPUT_DIR / "latest.txt"
    if not latest.exists():
        raise FileNotFoundError("No output/latest.txt found. Run generate_short.py first or pass --run-dir.")
    return Path(latest.read_text(encoding="utf-8").strip()).resolve()


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="Upload generated Short MP4 to YouTube.")
    parser.add_argument("--run-dir", type=str, default=None, help="Output run directory containing final.mp4.")
    parser.add_argument(
        "--privacy",
        type=str,
        default=os.getenv("YT_PRIVACY", "unlisted"),
        choices=["public", "unlisted", "private"],
    )
    args = parser.parse_args()

    run_dir = resolve_run_dir(args.run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    video_path = run_dir / "final.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video file: {video_path}")

    title = metadata["title"][:100]
    if "#shorts" not in title.lower():
        title = (title[:92] + " #Shorts").strip()

    body = {
        "snippet": {
            "title": title,
            "description": metadata.get("description", ""),
            "tags": metadata.get("tags", [])[:15],
            "categoryId": "27",  # Education
        },
        "status": {
            "privacyStatus": args.privacy,
            "selfDeclaredMadeForKids": False,
            # Disclose synthetic AI visuals where applicable
            "containsSyntheticMedia": True,
        },
    }

    youtube = get_youtube_service()
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    print(f"Uploading {video_path} as '{title}' ({args.privacy})...")
    try:
        response = None
        while response is None:
            status, response = request.next_chunk()
            if status:
                print(f"  progress: {int(status.progress() * 100)}%")
    except HttpError as exc:
        if "containsSyntheticMedia" in str(exc):
            body["status"].pop("containsSyntheticMedia", None)
            retry_media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True)
            request = youtube.videos().insert(part="snippet,status", body=body, media_body=retry_media)
            response = None
            while response is None:
                status, response = request.next_chunk()
                if status:
                    print(f"  retry progress: {int(status.progress() * 100)}%")
        else:
            raise

    video_id = response["id"]
    print(f"Uploaded successfully! https://youtube.com/shorts/{video_id}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"[error] Upload failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
