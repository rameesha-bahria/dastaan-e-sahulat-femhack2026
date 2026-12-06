"""Shared, local presentation assets for the Dastaan-e-Sahulat theme."""
from base64 import b64encode
from functools import lru_cache
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets" / "heritage"
FOREST, PAPER, INK, GOLD = "#294532", "#F3E5C9", "#493421", "#78382C"


def _asset_url(name, mime):
    return f"data:{mime};base64,{b64encode((ASSETS / name).read_bytes()).decode('ascii')}"


@lru_cache(maxsize=1)
def stylesheet():
    css = (ASSETS / "heritage.css").read_text(encoding="utf-8")
    for key, name in {
        "PARCHMENT": "parchment.svg", "LEATHER": "leather.svg", "AJRAK": "ajrak.svg",
        "MARGINS": "karachi-margins.svg", "POSTMARK": "postmark.svg",
        "NASTALIQ": "noto-nastaliq-urdu.woff2",
    }.items():
        mime = "font/woff2" if key == "NASTALIQ" else "image/svg+xml"
        if key == "NASTALIQ" and not (ASSETS / name).exists():
            css = css.replace('url("__NASTALIQ__") format("woff2")', 'local("Urdu Typesetting")')
        else:
            css = css.replace(f"__{key}__", _asset_url(name, mime))
    return css


def apply_theme():
    st.html(f"<style>{stylesheet()}</style>")


def masthead():
    st.html("""
        <header class="masthead" aria-label="Dastaan-e-Sahulat">
            <span class="masthead-arch" aria-hidden="true"></span>
            <span class="masthead-script" aria-hidden="true" lang="ur-PK" dir="rtl">داستانِ سہولت</span>
            <span class="masthead-urdu" lang="ur-PK" dir="rtl">سہولت</span>
            <h1 class="masthead-brand">SahulatAI</h1>
            <p class="masthead-tagline">Rooted in heritage. Driven by intelligence.</p>
        </header>
    """)


def sidebar_cover():
    st.sidebar.html("""
        <div class="ledger-cover">
            <div class="ledger-cover-urdu" lang="ur-PK" dir="rtl">سہولت</div>
            <div class="ledger-cover-name">SahulatAI</div>
            <div class="ledger-principles-ur" lang="ur-PK" dir="rtl">اتحاد، ایمان، تنظیم</div>
            <div class="ledger-principles-en">Unity, Faith, Discipline</div>
        </div>
    """)
