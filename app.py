"""AI Tamil Nadu Tour Guide Chat App — Streamlit entry point.

Run locally with:
    streamlit run app.py

Features
- Chat UI with user/assistant bubbles and structured JSON tour-plan cards
- Sidebar Chat History (multiple chats), New Chat, Clear Chat, Delete Chat
- Custom instructions: Budget, Language, Trip Days, Show Food Spots also?
- Food Spot Finder: top food spots with famous food, approximate rating and
  one-tap "Check Google Reviews" links to Google Maps
- Model controls: Temperature (0.0-1.0) and Max Tokens (100-1000)
- Cost Tracker: total tokens and estimated cost in INR (₹), plus per-message usage
- Friendly error handling: API failures never crash the app
"""

from __future__ import annotations

import html
import json
import logging
import math
import re
from typing import Any
from urllib.parse import quote_plus

import streamlit as st

from api_client import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    GENERIC_ERROR_MESSAGE,
    Pricing,
    TokenUsage,
    TourGuideError,
    generate_tour_guide,
    resolve_api_key,
    resolve_fallback_model,
    resolve_model_name,
)
from chat_manager import (
    BUDGET_OPTIONS,
    DEFAULT_BUDGET,
    DEFAULT_LANGUAGE,
    DEFAULT_TRIP_DAYS,
    LANGUAGE_OPTIONS,
    MAX_USER_MESSAGE_CHARS,
    TRIP_DAY_OPTIONS,
    ChatManager,
)

logger = logging.getLogger(__name__)

PAGE_TITLE = "AI Tamil Nadu Tour Guide"
PAGE_ICON = "🛕"

# ---------------------------------------------------------------------------
# Theme + layout CSS (mobile-first, big tap targets, warm Tamil Nadu palette)
# ---------------------------------------------------------------------------

APP_CSS = """
<style>
:root {
    --tn-saffron: #E86A17;
    --tn-saffron-deep: #C5520F;
    --tn-marigold: #F4A640;
    --tn-maroon: #7A2E1D;
    --tn-green: #1E6B52;
    --tn-green-soft: #E7F4EE;
    --tn-cream: #FFF9F0;
    --tn-cream-deep: #FFF1DC;
    --tn-card: #FFFFFF;
    --tn-border: #F0D7B8;
    --tn-text: #2D1B12;
    --tn-muted: #7B6253;
    --tn-shadow: 0 10px 28px rgba(122, 46, 29, 0.08);
}

html, body, .stApp {
    font-family: "Segoe UI", "Nirmala UI", "Latha", system-ui, -apple-system, sans-serif;
    color: var(--tn-text);
}

.stApp {
    background:
        radial-gradient(1100px 420px at 100% -5%, rgba(244, 166, 64, 0.28), transparent 62%),
        radial-gradient(800px 380px at -10% 18%, rgba(30, 107, 82, 0.10), transparent 60%),
        linear-gradient(180deg, #FFF9F0 0%, #FFFCF7 52%, #FFF4E4 100%);
    background-attachment: fixed;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1080px;
    padding-top: 1.4rem;
    padding-bottom: 7.5rem;
}

/* ---------------- Sidebar ---------------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFF7EA 0%, #FFF0DB 100%);
    border-right: 1px solid var(--tn-border);
}

[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: 1.1rem;
    padding-bottom: 2.5rem;
}

.side-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin-bottom: 0.15rem;
}

.side-brand-icon {
    width: 44px;
    height: 44px;
    border-radius: 14px;
    display: grid;
    place-items: center;
    font-size: 1.45rem;
    background: linear-gradient(135deg, #E86A17, #F4A640);
    box-shadow: 0 8px 16px rgba(232, 106, 23, 0.28);
}

.side-brand-title {
    font-size: 1.08rem;
    font-weight: 800;
    line-height: 1.15;
    color: var(--tn-maroon);
}

.side-brand-sub {
    font-size: 0.76rem;
    color: var(--tn-muted);
    margin-top: 2px;
}

.side-heading {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.92rem;
    font-weight: 800;
    color: var(--tn-maroon);
    letter-spacing: 0.01em;
    margin: 0.95rem 0 0.45rem 0;
}

.side-heading .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--tn-saffron);
    display: inline-block;
}

.sidebar-divider {
    height: 1px;
    margin: 0.9rem 0 0.2rem 0;
    background: linear-gradient(90deg, transparent, #E9CDA9 12%, #E9CDA9 88%, transparent);
}

[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] .stRadio label p {
    font-weight: 600;
    color: var(--tn-text);
}

[data-testid="stSidebar"] [data-testid="stRadioGroup"] {
    display: flex;
    gap: 0.4rem;
    width: 100%;
    flex-wrap: nowrap;
}

[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {
    flex: 1 1 0;
    min-width: 0;
    display: flex;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] {
    width: 100%;
    min-width: 0;
    margin: 0;
    padding: 0.5rem 0.35rem;
    min-height: 44px;
    border-radius: 12px;
    border: 1.5px solid #E8CFAF;
    background: rgba(255, 255, 255, 0.72);
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
    border-color: var(--tn-saffron);
    background: #FFFFFF;
}

[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div[data-selected="true"] [data-testid="stRadioOption"] {
    background: linear-gradient(135deg, #E86A17, #F29A3F);
    border-color: #E86A17;
    box-shadow: 0 6px 14px rgba(232, 106, 23, 0.24);
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {
    display: none;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] > div {
    align-items: center;
    justify-content: center;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"] p {
    margin: 0;
    font-size: 0.85rem;
    font-weight: 600;
    white-space: nowrap;
    color: var(--tn-text);
}

[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div[data-selected="true"] [data-testid="stRadioOption"] p {
    color: #FFFFFF !important;
    font-weight: 700;
}

[data-testid="stSidebar"] [data-testid="stRadioOption"]:focus-within {
    outline: 3px solid rgba(232, 106, 23, 0.28);
    outline-offset: 2px;
}

.st-key-trip_days label p {
    font-size: 0.82rem;
}

[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
    border-radius: 12px;
    min-height: 46px;
    background: #FFFFFF;
    border-color: #E8CFAF;
    font-size: 0.9rem;
}

[data-testid="stSidebar"] .stSlider {
    padding-top: 0.1rem;
}

[data-testid="stSidebar"] button {
    min-height: 46px;
    border-radius: 12px;
    font-weight: 700;
}

[data-testid="stSidebar"] .stButton button[kind="secondary"] {
    background: #FFFFFF;
    border: 1.5px solid #E8CFAF;
    color: var(--tn-maroon);
}

[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {
    border-color: var(--tn-saffron);
    color: var(--tn-saffron-deep);
    background: #FFFBF5;
}

[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: linear-gradient(135deg, #E86A17, #F29A3F);
    border: none;
    color: #FFFFFF;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #EFD5B3;
    border-radius: 16px;
    padding: 0.7rem 0.8rem;
    box-shadow: 0 6px 16px rgba(122, 46, 29, 0.06);
}

[data-testid="stMetricLabel"] {
    color: var(--tn-muted);
}

[data-testid="stMetricLabel"] p {
    font-size: 0.76rem !important;
    font-weight: 700;
    letter-spacing: 0.01em;
}

[data-testid="stMetricValue"] {
    color: var(--tn-maroon);
    font-size: 1.32rem;
    font-weight: 800;
}

.cost-breakdown {
    margin-top: 0.55rem;
    padding: 0.55rem 0.7rem;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.62);
    border: 1px dashed #E6C8A2;
    color: var(--tn-muted);
    font-size: 0.76rem;
    line-height: 1.5;
}

.cost-breakdown b {
    color: var(--tn-maroon);
}

/* ---------------- Main hero ---------------- */
.hero {
    position: relative;
    overflow: hidden;
    border-radius: 26px;
    padding: 1.55rem 1.7rem 1.5rem 1.7rem;
    margin-bottom: 1.1rem;
    background:
        radial-gradient(420px 220px at 92% 0%, rgba(255, 214, 153, 0.45), transparent 70%),
        linear-gradient(135deg, #7A2E1D 0%, #A63E1D 46%, #D95D13 100%);
    color: #FFF9F0;
    box-shadow: 0 18px 38px rgba(122, 46, 29, 0.24);
    border: 1px solid rgba(255, 230, 196, 0.25);
}

.hero::after {
    content: "";
    position: absolute;
    right: -70px;
    bottom: -95px;
    width: 270px;
    height: 270px;
    border-radius: 50%;
    border: 34px solid rgba(255, 214, 153, 0.12);
    pointer-events: none;
}

.hero-top {
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    position: relative;
    z-index: 1;
}

.hero-emblem {
    flex: 0 0 auto;
    width: 62px;
    height: 62px;
    border-radius: 20px;
    display: grid;
    place-items: center;
    font-size: 2rem;
    background: rgba(255, 249, 240, 0.14);
    border: 1px solid rgba(255, 230, 196, 0.38);
    backdrop-filter: blur(4px);
}

.hero-kicker {
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #FFD9A3;
    margin-bottom: 0.28rem;
}

.hero h1 {
    margin: 0;
    padding: 0;
    font-size: clamp(1.55rem, 3.6vw, 2.3rem);
    line-height: 1.16;
    font-weight: 800;
    color: #FFF9F0;
    letter-spacing: -0.015em;
}

.hero h1 span {
    display: block;
    color: #FFE0B5;
    font-weight: 600;
    font-size: 0.68em;
    margin-top: 0.12rem;
}

.hero p {
    margin: 0.6rem 0 0 0;
    max-width: 690px;
    color: rgba(255, 249, 240, 0.9);
    font-size: 0.95rem;
    line-height: 1.55;
}

.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.85rem;
}

.hero-tags span {
    display: inline-flex;
    align-items: center;
    padding: 0.32rem 0.62rem;
    border-radius: 999px;
    background: rgba(255, 249, 240, 0.13);
    border: 1px solid rgba(255, 230, 196, 0.3);
    color: #FFF3E2;
    font-size: 0.77rem;
    font-weight: 600;
}

/* ---------------- Setup banner ---------------- */
.setup-banner {
    display: flex;
    gap: 0.7rem;
    align-items: flex-start;
    padding: 0.95rem 1.05rem;
    margin-bottom: 0.8rem;
    border-radius: 16px;
    background: #FFF6E5;
    border: 1.5px solid #F0C27F;
    color: #62391B;
    font-size: 0.9rem;
    line-height: 1.5;
}

.setup-banner b {
    color: #7A2E1D;
}

/* ---------------- Welcome / empty state ---------------- */
.welcome-card {
    background: rgba(255, 255, 255, 0.84);
    border: 1px solid var(--tn-border);
    border-radius: 22px;
    padding: 1.25rem 1.35rem 1.15rem 1.35rem;
    box-shadow: var(--tn-shadow);
    margin-bottom: 0.9rem;
}

.welcome-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.65rem;
    border-radius: 999px;
    background: var(--tn-green-soft);
    color: var(--tn-green);
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    margin-bottom: 0.55rem;
}

.welcome-card h3 {
    margin: 0 0 0.35rem 0;
    padding: 0;
    font-size: 1.25rem;
    font-weight: 800;
    color: var(--tn-maroon);
}

.welcome-card p {
    margin: 0;
    color: #563F32;
    font-size: 0.93rem;
    line-height: 1.62;
}

.welcome-steps {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.9rem;
}

.welcome-steps span {
    display: inline-flex;
    align-items: center;
    padding: 0.36rem 0.62rem;
    border-radius: 10px;
    background: #FFF6E8;
    border: 1px solid #F1DDC3;
    color: #6B4732;
    font-size: 0.8rem;
    font-weight: 600;
}

.suggest-label {
    font-size: 0.8rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--tn-muted);
    margin: 0.25rem 0 0.15rem 0.15rem;
}

/* ---------------- Chat messages ---------------- */
[data-testid="stChatMessage"] {
    border-radius: 20px;
    padding: 0.85rem 1rem 0.8rem 0.9rem;
    margin-bottom: 0.2rem;
    border: 1px solid #EAD7BD;
    background: #FFFFFF;
    box-shadow: 0 7px 20px rgba(122, 46, 29, 0.06);
    gap: 0.7rem;
}

[class*="st-key-chat_user_"] [data-testid="stChatMessage"] {
    background: linear-gradient(135deg, #FFF1DF 0%, #FFE9D1 100%);
    border-color: #F2C48E;
    box-shadow: 0 7px 18px rgba(232, 106, 23, 0.09);
    max-width: 86%;
    margin-left: auto;
}

[class*="st-key-chat_assistant_"] [data-testid="stChatMessage"] {
    border-left: 5px solid var(--tn-green);
}

[data-testid="stChatMessage"] > div[aria-hidden="true"]:first-child {
    width: 42px;
    height: 42px;
    min-width: 42px;
    border-radius: 14px;
    background: #FFF3E0;
    border: 1.5px solid #F0D2AC;
    display: grid;
    place-items: center;
    font-size: 1.2rem;
    box-shadow: 0 4px 10px rgba(122, 46, 29, 0.10);
}

[class*="st-key-chat_user_"] [data-testid="stChatMessage"] > div[aria-hidden="true"]:first-child {
    background: linear-gradient(135deg, #E86A17, #F4A640);
    border-color: #E86A17;
}

[class*="st-key-chat_assistant_"] [data-testid="stChatMessage"] > div[aria-hidden="true"]:first-child {
    background: var(--tn-green-soft);
    border-color: #C4E0D3;
}

[data-testid="stChatMessageContent"] {
    font-size: 0.97rem;
    line-height: 1.62;
    color: var(--tn-text);
}

[data-testid="stChatMessageContent"] p {
    margin-bottom: 0.45rem;
}

[data-testid="stChatMessageContent"] p:last-child {
    margin-bottom: 0;
}

.msg-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem;
    margin-top: 0.55rem;
    padding-top: 0.5rem;
    border-top: 1px dashed #E9D6BD;
    color: var(--tn-muted);
    font-size: 0.74rem;
    font-weight: 600;
    line-height: 1.45;
}

.msg-meta .pill {
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.48rem;
    border-radius: 999px;
    background: #FFF6E9;
    border: 1px solid #F0DDC3;
    color: #6B4A36;
}

/* ---------------- Structured tour plan ---------------- */
.plan-shell {
    margin-top: 0.75rem;
    padding: 0.9rem 0.9rem 0.85rem 0.9rem;
    border-radius: 18px;
    background:
        radial-gradient(320px 160px at 100% 0%, rgba(244, 166, 64, 0.16), transparent 70%),
        #FFFBF5;
    border: 1px solid #EED7B8;
}

.plan-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    margin-bottom: 0.65rem;
    flex-wrap: wrap;
}

.plan-kicker {
    font-size: 0.66rem;
    font-weight: 800;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--tn-saffron-deep);
}

.plan-title {
    font-size: 1rem;
    font-weight: 800;
    color: var(--tn-maroon);
    margin-top: 2px;
}

.plan-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.3rem 0.65rem;
    border-radius: 999px;
    background: linear-gradient(135deg, #1E6B52, #2E8B6D);
    color: #FFFFFF;
    font-size: 0.76rem;
    font-weight: 800;
    white-space: nowrap;
}

.plan-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.65rem;
}

.plan-card {
    background: #FFFFFF;
    border: 1px solid #EFDCC3;
    border-radius: 15px;
    padding: 0.75rem 0.78rem 0.7rem 0.78rem;
    box-shadow: 0 4px 12px rgba(122, 46, 29, 0.05);
}

.plan-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.35rem;
}

.plan-day {
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.52rem;
    border-radius: 999px;
    background: linear-gradient(135deg, #E86A17, #F4A640);
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.03em;
}

.plan-pin {
    font-size: 1rem;
}

.plan-place {
    font-size: 0.98rem;
    font-weight: 800;
    color: var(--tn-maroon);
    line-height: 1.35;
    margin-bottom: 0.5rem;
    overflow-wrap: anywhere;
}

.plan-fact {
    display: flex;
    gap: 0.45rem;
    align-items: flex-start;
    margin-top: 0.38rem;
}

.plan-ico {
    flex: 0 0 auto;
    font-size: 0.86rem;
    line-height: 1.35;
}

.plan-label {
    font-size: 0.66rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #9A775C;
}

.plan-value {
    font-size: 0.84rem;
    line-height: 1.42;
    color: #3C291E;
    overflow-wrap: anywhere;
}

.plan-empty {
    margin-top: 0.5rem;
    padding: 0.65rem 0.8rem;
    border-radius: 12px;
    border: 1px dashed #E8CFAF;
    background: #FFFBF5;
    color: var(--tn-muted);
    font-size: 0.82rem;
}

/* ---------------- Top food spots ---------------- */
.food-shell {
    margin-top: 0.75rem;
    padding: 0.9rem 0.9rem 0.85rem 0.9rem;
    border-radius: 18px;
    background:
        radial-gradient(320px 160px at 0% 0%, rgba(30, 107, 82, 0.12), transparent 72%),
        #FFFBF5;
    border: 1px solid #DCEADF;
}

.food-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    margin-bottom: 0.65rem;
    flex-wrap: wrap;
}

.food-kicker {
    font-size: 0.66rem;
    font-weight: 800;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--tn-green);
}

.food-title {
    font-size: 1.02rem;
    font-weight: 800;
    color: var(--tn-maroon);
    margin-top: 2px;
    line-height: 1.3;
}

.food-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.3rem 0.65rem;
    border-radius: 999px;
    background: linear-gradient(135deg, #1E6B52, #2E8B6D);
    color: #FFFFFF;
    font-size: 0.76rem;
    font-weight: 800;
    white-space: nowrap;
}

.food-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 0.65rem;
}

.food-card {
    display: flex;
    flex-direction: column;
    background: #FFFFFF;
    border: 1px solid #E6D8C4;
    border-radius: 15px;
    padding: 0.8rem 0.8rem 0.78rem 0.8rem;
    box-shadow: 0 4px 12px rgba(122, 46, 29, 0.05);
}

.food-card-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.55rem;
    margin-bottom: 0.55rem;
}

.food-shop {
    font-size: 1rem;
    font-weight: 800;
    color: var(--tn-maroon);
    line-height: 1.32;
    overflow-wrap: anywhere;
}

.food-place {
    display: inline-flex;
    align-items: center;
    gap: 0.2rem;
    margin-top: 0.22rem;
    color: var(--tn-muted);
    font-size: 0.76rem;
    font-weight: 600;
}

.food-rating {
    flex: 0 0 auto;
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    gap: 0.1rem;
    padding: 0.3rem 0.5rem;
    border-radius: 11px;
    background: #FFF6E5;
    border: 1px solid #F0D7AE;
    color: var(--tn-maroon);
    font-size: 0.86rem;
    font-weight: 800;
    white-space: nowrap;
}

.food-rating small {
    font-size: 0.58rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #9A775C;
}

.food-fact {
    display: flex;
    gap: 0.45rem;
    align-items: flex-start;
    margin-bottom: 0.55rem;
}

.food-review-btn {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    min-height: 46px;
    margin-top: auto;
    padding: 0.6rem 0.8rem;
    border-radius: 13px;
    background: linear-gradient(135deg, #1E6B52, #2E8B6D);
    color: #FFFFFF !important;
    font-size: 0.88rem;
    font-weight: 800;
    text-align: center;
    text-decoration: none !important;
    box-shadow: 0 6px 14px rgba(30, 107, 82, 0.22);
    transition: transform 0.12s ease, box-shadow 0.12s ease, filter 0.12s ease;
    -webkit-tap-highlight-color: transparent;
}

.food-review-btn:hover {
    color: #FFFFFF !important;
    text-decoration: none !important;
    filter: brightness(1.06);
    box-shadow: 0 8px 18px rgba(30, 107, 82, 0.28);
    transform: translateY(-1px);
}

.food-review-btn:focus-visible {
    outline: 3px solid rgba(30, 107, 82, 0.35);
    outline-offset: 2px;
}

.food-note {
    margin-top: 0.6rem;
    color: var(--tn-muted);
    font-size: 0.72rem;
    line-height: 1.45;
}

/* ---------------- Expanders, alerts, buttons ---------------- */
[data-testid="stExpander"] details {
    border-radius: 14px;
    border: 1px solid #EAD7BD;
    background: rgba(255, 255, 255, 0.78);
}

[data-testid="stExpander"] summary {
    font-weight: 700;
    color: var(--tn-maroon);
}

[data-testid="stAlert"] {
    border-radius: 14px;
}

[data-testid="stChatMessage"] .stButton button,
.stMain .stButton button {
    min-height: 48px;
    border-radius: 14px;
    font-weight: 700;
    white-space: normal;
    line-height: 1.3;
}

.stMain .stButton button[kind="secondary"] {
    background: #FFFFFF;
    border: 1.5px solid #EAD2B4;
    color: var(--tn-maroon);
    box-shadow: 0 4px 12px rgba(122, 46, 29, 0.05);
}

.stMain .stButton button[kind="secondary"]:hover {
    border-color: var(--tn-saffron);
    background: #FFFBF5;
    color: var(--tn-saffron-deep);
}

.stMain .stButton button[kind="primary"] {
    background: linear-gradient(135deg, #E86A17, #F29A3F);
    border: none;
    color: #FFFFFF;
    box-shadow: 0 8px 18px rgba(232, 106, 23, 0.24);
}

/* ---------------- Chat input ---------------- */
[data-testid="stBottomBlockContainer"] {
    background: linear-gradient(180deg, rgba(255, 249, 240, 0.0) 0%, rgba(255, 249, 240, 0.96) 34%, #FFF9F0 100%);
    padding-bottom: 1rem;
    padding-top: 0.4rem;
}

[data-testid="stChatInput"] {
    border-radius: 18px;
    border: 2px solid #EDCFA9;
    background: #FFFFFF;
    box-shadow: 0 12px 30px rgba(122, 46, 29, 0.13);
    padding: 0.25rem 0.35rem;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--tn-saffron);
    box-shadow: 0 0 0 4px rgba(232, 106, 23, 0.14), 0 12px 30px rgba(122, 46, 29, 0.13);
}

[data-testid="stChatInput"] textarea {
    font-size: 1rem;
    color: var(--tn-text);
    min-height: 46px;
}

[data-testid="stChatInputSubmitButton"] {
    background: linear-gradient(135deg, #E86A17, #F29A3F) !important;
    color: #FFFFFF !important;
    border-radius: 13px !important;
    min-width: 44px;
    min-height: 44px;
}

.app-footer {
    margin-top: 1rem;
    padding: 0.75rem 0.25rem 0.25rem 0.25rem;
    text-align: center;
    color: #927764;
    font-size: 0.76rem;
    line-height: 1.55;
}

/* ---------------- Mobile ---------------- */
@media (max-width: 760px) {
    .block-container {
        padding-left: 0.9rem;
        padding-right: 0.9rem;
        padding-top: 0.9rem;
    }

    .hero {
        padding: 1.15rem 1.05rem 1.1rem 1.05rem;
        border-radius: 22px;
    }

    .hero-top {
        gap: 0.75rem;
    }

    .hero-emblem {
        width: 48px;
        height: 48px;
        border-radius: 15px;
        font-size: 1.55rem;
    }

    .hero p {
        font-size: 0.9rem;
    }

    .welcome-card {
        padding: 1.05rem 1rem 0.95rem 1rem;
        border-radius: 18px;
    }

    [data-testid="stChatMessage"] {
        padding: 0.76rem 0.78rem 0.72rem 0.72rem;
        border-radius: 17px;
    }

    [data-testid="stChatMessage"] > div[aria-hidden="true"]:first-child {
        width: 36px;
        height: 36px;
        min-width: 36px;
        border-radius: 12px;
        font-size: 1.05rem;
    }

    [class*="st-key-chat_user_"] [data-testid="stChatMessage"] {
        max-width: 94%;
    }

    .plan-grid {
        grid-template-columns: 1fr;
    }

    .food-grid {
        grid-template-columns: 1fr;
    }

    /* Stack columns inside the main area for thumb-friendly layout. */
    .stMain div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
        gap: 0.55rem;
    }

    .stMain div[data-testid="stColumn"] {
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 100% !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadioOption"] p {
        font-size: 0.8rem;
    }
}
</style>
"""


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_inr(amount: float) -> str:
    """Format a rupee amount for display; small values keep four decimals."""
    try:
        value = float(amount or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0:
        return "₹0.00"
    if value < 1:
        return f"₹{value:.4f}"
    return f"₹{value:,.2f}"


def format_usage_meta(usage: TokenUsage) -> str:
    """Compact per-message token + cost line shown under an assistant reply."""
    estimate_note = " · estimated" if usage.estimated else ""
    return (
        f"{usage.total_tokens:,} tokens "
        f"(in {usage.prompt_tokens:,} + out {usage.completion_tokens:,}) · "
        f"{format_inr(usage.cost_inr)}{estimate_note}"
    )


def build_google_reviews_url(shop_name: str, place_name: str) -> str:
    """Build a Google Maps search URL for ``<shop name + place name>`` reviews."""
    clean_shop = " ".join(str(shop_name or "").split())
    clean_place = " ".join(str(place_name or "").split())
    query = " ".join(part for part in (clean_shop, clean_place) if part).strip()
    return f"https://www.google.com/maps/search/?api=1&query={quote_plus(query)}"


def format_approx_rating(value: Any) -> str:
    """Format an approximate rating as ``⭐ 4.5`` with a safe fallback."""
    if isinstance(value, bool):
        return "⭐ N/A"
    if isinstance(value, str):
        match = re.search(r"\d+(?:\.\d+)?", value)
        if match is None:
            return "⭐ N/A"
        value = match.group()
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return "⭐ N/A"
    if not math.isfinite(rating):
        return "⭐ N/A"
    rating = round(max(1.0, min(5.0, rating)), 1)
    return f"⭐ {rating:.1f}"


# ---------------------------------------------------------------------------
# State + sidebar
# ---------------------------------------------------------------------------


def init_state() -> None:
    """Create per-session state once; Streamlit reruns reuse this object."""
    if not isinstance(st.session_state.get("chat_manager"), ChatManager):
        st.session_state["chat_manager"] = ChatManager()
    if "failed_turn" not in st.session_state:
        st.session_state["failed_turn"] = None


def render_sidebar(
    chat_manager: ChatManager, *, key_present: bool
) -> tuple[str, str, int, float, int, bool]:
    """Render sidebar controls.

    Returns ``(budget, language, trip_days, temperature, max_tokens, show_food_spots)``.
    """
    with st.sidebar:
        st.markdown(
            """
            <div class="side-brand">
                <div class="side-brand-icon">🛕</div>
                <div>
                    <div class="side-brand-title">TN Tour Guide</div>
                    <div class="side-brand-sub">Your AI guide from Madurai</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---------------- Chat History ----------------
        st.markdown(
            '<div class="side-heading"><span class="dot"></span>💬 Chat History</div>',
            unsafe_allow_html=True,
        )
        conversation_ids = [conversation.id for conversation in chat_manager.conversations]
        active_index = conversation_ids.index(chat_manager.active_id)
        selected_id = st.selectbox(
            "Chat History",
            options=conversation_ids,
            index=active_index,
            format_func=chat_manager.conversation_label,
            # Include the message count so the visible title refreshes after a
            # request (Streamlit otherwise keeps the first formatted label).
            key=(
                f"history_select_{chat_manager.active_id}_"
                f"{len(chat_manager.active_conversation.messages)}"
            ),
            label_visibility="collapsed",
        )
        if selected_id and selected_id != chat_manager.active_id:
            chat_manager.switch_conversation(selected_id)
            st.session_state["failed_turn"] = None
            st.rerun()

        if st.button("➕ New Chat", key="new_chat", type="primary", width="stretch"):
            st.session_state["failed_turn"] = None
            if chat_manager.get_messages():
                chat_manager.new_conversation()
            st.rerun()

        action_col1, action_col2 = st.columns(2)
        with action_col1:
            if st.button("🧹 Clear Chat", key="clear_chat", width="stretch"):
                chat_manager.clear_active_conversation()
                st.session_state["failed_turn"] = None
                st.rerun()
        with action_col2:
            if st.button("🗑️ Delete", key="delete_chat", width="stretch"):
                chat_manager.delete_conversation(chat_manager.active_id)
                st.session_state["failed_turn"] = None
                st.rerun()

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # ---------------- Custom Instructions ----------------
        st.markdown(
            '<div class="side-heading"><span class="dot"></span>🎛️ Custom Instructions</div>',
            unsafe_allow_html=True,
        )
        budget = st.radio(
            "Budget",
            options=list(BUDGET_OPTIONS),
            index=BUDGET_OPTIONS.index(DEFAULT_BUDGET),
            horizontal=True,
            key="budget",
            width="stretch",
        )
        language = st.radio(
            "Language",
            options=list(LANGUAGE_OPTIONS),
            index=LANGUAGE_OPTIONS.index(DEFAULT_LANGUAGE),
            horizontal=True,
            key="language",
            width="stretch",
        )
        trip_days = st.radio(
            "Trip Days",
            options=list(TRIP_DAY_OPTIONS),
            index=TRIP_DAY_OPTIONS.index(DEFAULT_TRIP_DAYS),
            format_func=lambda days: f"{days} Day" if int(days) == 1 else f"{days} Days",
            horizontal=True,
            key="trip_days",
            width="stretch",
        )
        show_food_spots = st.checkbox(
            "Show Food Spots also?",
            value=False,
            key="show_food_spots",
            help=(
                "Off: food spots appear when you ask about a place. "
                "On: every reply includes top food spots with Google review links."
            ),
        )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # ---------------- Model parameters ----------------
        st.markdown(
            '<div class="side-heading"><span class="dot"></span>⚙️ Model Settings</div>',
            unsafe_allow_html=True,
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_TEMPERATURE,
            step=0.05,
            format="%.2f",
            key="temperature",
            help=(
                "Controls creativity. Low values (0.0-0.3) give focused, factual answers; "
                "higher values (0.7-1.0) give more varied, imaginative ideas."
            ),
        )
        max_tokens = st.slider(
            "Max Tokens",
            min_value=100,
            max_value=1000,
            value=DEFAULT_MAX_TOKENS,
            step=50,
            key="max_tokens",
            help=(
                "Caps the length of each JSON reply (reply + tour plan). "
                "Use 500+ for multi-day plans; smaller values save tokens and cost."
            ),
        )
        if int(trip_days) >= 2 and int(max_tokens) < 400:
            st.caption("⚠️ Max Tokens is low for a multi-day plan — 500 or more avoids cut-off JSON.")

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # ---------------- Cost Tracker ----------------
        st.markdown(
            '<div class="side-heading"><span class="dot"></span>📊 Cost Tracker</div>',
            unsafe_allow_html=True,
        )
        totals = chat_manager.total_usage()
        pricing = Pricing.from_env()
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.metric("Total Tokens", f"{totals.total_tokens:,}")
        with metric_col2:
            st.metric("Total Cost (₹)", format_inr(totals.cost_inr))
        estimated_note = (
            "<br>⚠️ Some token counts were estimated locally."
            if totals.estimated
            else ""
        )
        chat_count = chat_manager.conversation_count
        chat_label = "1 chat" if chat_count == 1 else f"{chat_count} chats"
        st.markdown(
            f"""
            <div class="cost-breakdown">
                <b>Input:</b> {totals.prompt_tokens:,} tokens &nbsp;·&nbsp;
                <b>Output:</b> {totals.completion_tokens:,} tokens<br>
                Across {chat_label} this session. Estimated at ₹{pricing.usd_to_inr:g}/$1
                (model-specific Gemini Flash-Lite rates).{estimated_note}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        # ---------------- System prompt + status ----------------
        with st.expander("🧠 View System Prompt", expanded=False):
            st.caption(
                "Base persona + your custom instructions + JSON rules. "
                "It is sent separately from chat history on every request."
            )
            preview_prompt = chat_manager.build_system_prompt(
                budget=budget,
                language=language,
                trip_days=int(trip_days),
                show_food_spots=bool(show_food_spots),
            )
            st.code(preview_prompt, language="text", wrap_lines=True)

        key_badge = "🟢 Gemini key detected" if key_present else "🔴 API key not set"
        primary_model = resolve_model_name()
        fallback_model = resolve_fallback_model(primary_model)
        fallback_note = (
            f" (fallback: `{fallback_model}` when busy)" if fallback_model else ""
        )
        st.caption(f"🤖 Model: `{primary_model}`{fallback_note}  \n{key_badge}")

    return (
        budget,
        language,
        int(trip_days),
        float(temperature),
        int(max_tokens),
        bool(show_food_spots),
    )


# ---------------------------------------------------------------------------
# Main content renderers
# ---------------------------------------------------------------------------


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero">
            <div class="hero-top">
                <div class="hero-emblem">🛕</div>
                <div>
                    <div class="hero-kicker">AI Tamil Nadu Tour Guide</div>
                    <h1>Vanakkam! <span>Ungaloda TN trip, namma plan.</span></h1>
                    <p>
                        Ask about temples, food, beaches, hill stations and budgets —
                        get a friendly reply and a ready-to-go day-by-day plan in seconds.
                    </p>
                    <div class="hero-tags">
                        <span>🗺️ JSON tour plans</span>
                        <span>💰 Live token &amp; ₹ cost tracker</span>
                        <span>🗣️ Tamil · English · Tanglish</span>
                        <span>🧠 Remembers your chat</span>
                    </div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_setup_help() -> None:
    """Explain API-key setup when no key is configured."""
    st.markdown(
        """
        <div class="setup-banner">
            <span style="font-size:1.15rem;">🔑</span>
            <div>
                <b>One quick setup step:</b> add your free Google Gemini API key and refresh.
                The app reads <code>st.secrets["GEMINI_API_KEY"]</code> on Streamlit Cloud
                and falls back to <code>GEMINI_API_KEY</code> from your <code>.env</code> file locally.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Where do I add GEMINI_API_KEY?", expanded=False):
        st.markdown(
            "**1. Get a free key** from [Google AI Studio](https://aistudio.google.com/app/apikey).\n\n"
            "**2. Local run:** copy `.env.example` to `.env` in the project folder and paste your key."
        )
        st.code("GEMINI_API_KEY=your_gemini_api_key_here", language="bash")
        st.markdown(
            "**3. Streamlit Community Cloud:** open your app → **Manage app → Settings → Secrets** "
            "and paste:"
        )
        st.code('GEMINI_API_KEY = "your_gemini_api_key_here"', language="toml")
        st.caption("Never commit your real key. `.env` and `.streamlit/secrets.toml` are git-ignored.")


def render_plan(plan: list[dict[str, Any]]) -> None:
    """Render a structured tour plan as cards plus its raw JSON."""
    if not plan:
        return

    count = len(plan)
    badge_day_word = "Day" if count == 1 else "Days"
    cards: list[str] = []
    for item in plan:
        day = html.escape(str(item.get("day", "")))
        place = html.escape(str(item.get("place", "Tamil Nadu")))
        timing = html.escape(str(item.get("timing", "Flexible")))
        cost = html.escape(str(item.get("cost", "Cost not specified")))
        food = html.escape(str(item.get("food", "Local Tamil Nadu food")))
        cards.append(
            f"""
            <div class="plan-card">
                <div class="plan-card-top">
                    <span class="plan-day">Day {day}</span>
                    <span class="plan-pin">📍</span>
                </div>
                <div class="plan-place">{place}</div>
                <div class="plan-fact">
                    <span class="plan-ico">⏰</span>
                    <div>
                        <div class="plan-label">Timing</div>
                        <div class="plan-value">{timing}</div>
                    </div>
                </div>
                <div class="plan-fact">
                    <span class="plan-ico">💸</span>
                    <div>
                        <div class="plan-label">Approx. cost</div>
                        <div class="plan-value">{cost}</div>
                    </div>
                </div>
                <div class="plan-fact">
                    <span class="plan-ico">🍛</span>
                    <div>
                        <div class="plan-label">Must-try food</div>
                        <div class="plan-value">{food}</div>
                    </div>
                </div>
            </div>
            """
        )

    plan_html = f"""
    <div class="plan-shell">
        <div class="plan-head">
            <div>
                <div class="plan-kicker">Structured Tour Plan · JSON</div>
                <div class="plan-title">🗺️ Your {count}-Day Tamil Nadu Itinerary</div>
            </div>
            <span class="plan-badge">{count} {badge_day_word}</span>
        </div>
        <div class="plan-grid">
            {''.join(cards)}
        </div>
    </div>
    """
    # st.html renders our HTML directly instead of passing it through Markdown,
    # which would turn indented plan markup into a code block.
    st.html(plan_html)

    with st.expander("🔎 View Tour Plan JSON", expanded=False):
        st.code(json.dumps(plan, ensure_ascii=False, indent=2), language="json")
        st.caption("Exact structured data returned by Gemini: day, place, timing, cost, food.")


def render_food_spots(food_spots: list[dict[str, Any]]) -> None:
    """Render top food spots with ratings and one-tap Google review links."""
    spots = [spot for spot in food_spots if isinstance(spot, dict)]
    if not spots:
        return

    cards: list[str] = []
    for item in spots:
        shop_raw = str(item.get("shop_name") or "").strip() or "Local food spot"
        place_raw = str(item.get("place") or "").strip() or "Tamil Nadu"
        famous_raw = (
            str(item.get("famous_food") or "").strip() or "Local Tamil Nadu food"
        )
        rating_text = format_approx_rating(item.get("approx_rating"))
        review_url = build_google_reviews_url(shop_raw, place_raw)

        shop = html.escape(shop_raw)
        place = html.escape(place_raw)
        famous = html.escape(famous_raw)
        rating = html.escape(rating_text)
        href = html.escape(review_url, quote=True)
        cards.append(
            f"""
            <div class="food-card">
                <div class="food-card-top">
                    <div>
                        <div class="plan-label">Shop Name</div>
                        <div class="food-shop">{shop}</div>
                        <div class="food-place">📍 {place}</div>
                    </div>
                    <div class="food-rating">
                        <small>Approx. Rating</small>
                        <span>{rating}</span>
                    </div>
                </div>
                <div class="food-fact">
                    <span class="plan-ico">🍛</span>
                    <div>
                        <div class="plan-label">Famous Food</div>
                        <div class="plan-value">{famous}</div>
                    </div>
                </div>
                <a class="food-review-btn" href="{href}" target="_blank" rel="noopener noreferrer">Check Google Reviews</a>
            </div>
            """
        )

    count = len(spots)
    spot_word = "Spot" if count == 1 else "Spots"
    food_html = f"""
    <div class="food-shell">
        <div class="food-head">
            <div>
                <div class="food-kicker">Local Food Finder · Google Reviews</div>
                <div class="food-title">🍽️ Top Food Spots Near This Place</div>
            </div>
            <span class="food-badge">{count} {spot_word}</span>
        </div>
        <div class="food-grid">
            {''.join(cards)}
        </div>
        <div class="food-note">
            Ratings are approximate estimates. Tap “Check Google Reviews” to open
            Google Maps for live reviews, timings and directions.
        </div>
    </div>
    """
    st.html(food_html)


def render_message(message: dict[str, Any], index: int) -> None:
    """Render one stored user or assistant message as a chat bubble."""
    role = message.get("role")
    if role == "user":
        with st.container(key=f"chat_user_{index}"):
            with st.chat_message("user", avatar="🧳"):
                st.markdown(str(message.get("content", "")))
        return

    if role == "assistant":
        with st.container(key=f"chat_assistant_{index}"):
            with st.chat_message("assistant", avatar="🛕"):
                st.markdown(str(message.get("content", "")))
                plan = message.get("tour_plan") or []
                if plan:
                    render_plan(plan)
                food_spots = message.get("food_spots") or []
                if food_spots:
                    render_food_spots(food_spots)
                usage_data = message.get("usage")
                if usage_data:
                    usage = TokenUsage.from_dict(usage_data)
                    st.markdown(
                        f"""
                        <div class="msg-meta">
                            <span class="pill">🔢 {html.escape(format_usage_meta(usage))}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


def render_messages(messages: list[dict[str, Any]]) -> None:
    for index, message in enumerate(messages):
        render_message(message, index)


def render_failed_turn(failed: dict[str, Any]) -> bool:
    """Show the failed prompt + friendly error. Returns True when Retry is clicked."""
    prompt = str(failed.get("prompt") or "").strip()
    if prompt:
        with st.container(key="chat_user_failed"):
            with st.chat_message("user", avatar="🧳"):
                st.markdown(prompt)

    st.error(str(failed.get("error") or GENERIC_ERROR_MESSAGE), icon="⚠️")
    retry_col, note_col = st.columns([1, 2])
    with retry_col:
        retry_clicked = st.button(
            "🔄 Try Again", key="retry_failed_turn", type="primary", width="stretch"
        )
    with note_col:
        st.caption("No worries — your earlier chat is safe. Retry, or simply type a new question below.")
    return bool(retry_clicked)


def quick_prompts(trip_days: int) -> list[tuple[str, str]]:
    """(button label, prompt) suggestions for the empty state."""
    return [
        (
            f"🗺️ Plan a {trip_days}-day Madurai trip",
            f"Plan a {trip_days}-day trip to Madurai with temples, local food and budget tips.",
        ),
        (
            "🍛 Must-try food under ₹500",
            "What are the must-try local foods in Madurai for a budget traveller?",
        ),
        (
            "🏖️ Rameswaram & Kanyakumari tips",
            "Share practical travel tips for visiting Rameswaram and Kanyakumari.",
        ),
    ]


def render_welcome(trip_days: int) -> str | None:
    """Empty-state welcome card + quick buttons. Returns a clicked prompt, if any."""
    st.markdown(
        """
        <div class="welcome-card">
            <div class="welcome-badge">🪔 Ready when you are</div>
            <h3>Ethula irundhu start pannalam?</h3>
            <p>
                Tell me where you are going, how many days you have and what you love —
                temples, food, beaches, hill stations or budget shopping. I reply in your
                chosen language and turn trip requests into a structured day-by-day plan.
            </p>
            <div class="welcome-steps">
                <span>1️⃣ Set budget, language &amp; days in the sidebar</span>
                <span>2️⃣ Ask anything about Tamil Nadu</span>
                <span>3️⃣ Get a reply + JSON tour plan</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="suggest-label">Try a quick question</div>', unsafe_allow_html=True)

    clicked_prompt: str | None = None
    columns = st.columns(3)
    for index, (column, (label, prompt)) in enumerate(zip(columns, quick_prompts(trip_days))):
        with column:
            if st.button(label, key=f"quick_prompt_{index}", width="stretch"):
                clicked_prompt = prompt
    return clicked_prompt


def render_footer() -> None:
    st.markdown(
        """
        <div class="app-footer">
            🛕 Built with Streamlit + Google Gemini · AI replies can make mistakes —
            please verify prices and timings before you travel.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Prompt handling (API call + robust error rollback)
# ---------------------------------------------------------------------------


def submit_prompt(
    raw_prompt: str,
    *,
    chat_manager: ChatManager,
    budget: str,
    language: str,
    trip_days: int,
    temperature: float,
    max_tokens: int,
    show_food_spots: bool = False,
) -> None:
    """Send one prompt to Gemini and update chat state safely.

    On any failure the unanswered user message is rolled back from history and
    stored in ``st.session_state["failed_turn"]`` so the UI can show a friendly
    error with a Retry button — the app never crashes and history stays valid.
    """
    prompt = (raw_prompt or "").strip()
    if not prompt:
        return

    conversation_id = chat_manager.active_id
    st.session_state["failed_turn"] = None

    try:
        chat_manager.add_user_message(prompt)
    except ValueError as exc:
        st.session_state["ui_notice"] = str(exc)
        return

    try:
        system_prompt = chat_manager.build_system_prompt(
            budget=budget,
            language=language,
            trip_days=trip_days,
            show_food_spots=show_food_spots,
        )
        api_history = chat_manager.get_api_contents()
        result = generate_tour_guide(
            messages=api_history,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            max_plan_days=trip_days,
        )
    except TourGuideError as exc:
        chat_manager.remove_last_user_message()
        st.session_state["failed_turn"] = {
            "conversation_id": conversation_id,
            "prompt": prompt,
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
        logger.info("Tour guide request failed (%s): %s", type(exc).__name__, exc)
        return
    except Exception:  # Last-resort guard: never show a Streamlit stack trace to users.
        chat_manager.remove_last_user_message()
        logger.exception("Unexpected error while generating a tour guide reply")
        st.session_state["failed_turn"] = {
            "conversation_id": conversation_id,
            "prompt": prompt,
            "error": GENERIC_ERROR_MESSAGE,
            "error_type": "UnexpectedError",
        }
        return

    chat_manager.add_assistant_message(
        result.reply,
        tour_plan=result.tour_plan,
        food_spots=getattr(result, "food_spots", []) or [],
        usage=result.usage,
        model=result.model,
    )


def _spinner_text() -> str:
    return "🛕 Your Madurai guide is planning..."


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    init_state()

    chat_manager: ChatManager = st.session_state["chat_manager"]
    key_present = resolve_api_key() is not None

    (
        budget,
        language,
        trip_days,
        temperature,
        max_tokens,
        show_food_spots,
    ) = render_sidebar(chat_manager, key_present=key_present)

    render_hero()
    if not key_present:
        render_setup_help()

    messages = chat_manager.get_messages()
    failed = st.session_state.get("failed_turn")
    if not isinstance(failed, dict) or failed.get("conversation_id") != chat_manager.active_id:
        failed = None

    action_prompt: str | None = None
    if not messages and failed is None:
        action_prompt = render_welcome(trip_days)
    else:
        render_messages(messages)
        if failed is not None:
            if render_failed_turn(failed):
                action_prompt = str(failed.get("prompt") or "")

    notice = st.session_state.pop("ui_notice", None)
    if notice:
        st.warning(str(notice), icon="✍️")

    render_footer()

    # Handle quick-prompt / Retry buttons before reading the chat input.
    if action_prompt:
        with st.spinner(_spinner_text()):
            submit_prompt(
                action_prompt,
                chat_manager=chat_manager,
                budget=budget,
                language=language,
                trip_days=trip_days,
                temperature=temperature,
                max_tokens=max_tokens,
                show_food_spots=show_food_spots,
            )
        st.rerun()

    prompt = st.chat_input(
        "Ask your Tamil Nadu trip...",
        max_chars=MAX_USER_MESSAGE_CHARS,
    )
    if prompt:
        with st.spinner(_spinner_text()):
            submit_prompt(
                str(prompt),
                chat_manager=chat_manager,
                budget=budget,
                language=language,
                trip_days=trip_days,
                temperature=temperature,
                max_tokens=max_tokens,
                show_food_spots=show_food_spots,
            )
        st.rerun()


if __name__ == "__main__":
    main()
