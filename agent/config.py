"""Read local credentials without exposing them."""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def setting(name, default=""):
    try:
        secret = st.secrets.get(name)
    except FileNotFoundError:
        secret = None
    if isinstance(secret, (str, int)) and str(secret).strip():
        return str(secret).strip()
    return os.environ.get(name, "").strip() or default


def gemini_api_key():
    # A key already set in the shell takes precedence over the workspace file.
    load_dotenv(ROOT / ".env", override=False)
    return setting("GEMINI_API_KEY")
