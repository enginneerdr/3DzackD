#!/usr/bin/env python3
"""One-time helper to generate YT_REFRESH_TOKEN for GitHub Secrets.

Usage:
  1. Download your Desktop OAuth JSON from Google Cloud Console as client_secret.json
  2. Run: python scripts/get_youtube_token.py
  3. Copy YT_CLIENT_ID, YT_CLIENT_SECRET, and YT_REFRESH_TOKEN into GitHub Repo Secrets.
"""

from pathlib import Path
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main() -> None:
    secret_file = Path("client_secret.json")
    if not secret_file.exists():
        raise FileNotFoundError("Place client_secret.json in the project root first.")

    flow = InstalledAppFlow.from_client_secrets_file(str(secret_file), SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    print("\nAdd these to GitHub -> Settings -> Secrets and variables -> Actions:\n")
    print(f"YT_CLIENT_ID={creds.client_id}")
    print(f"YT_CLIENT_SECRET={creds.client_secret}")
    print(f"YT_REFRESH_TOKEN={creds.refresh_token}")


if __name__ == "__main__":
    main()
