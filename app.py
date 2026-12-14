"""Voice of Customer — Sentiment & Topic Intelligence Dashboard.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import html as html_lib
import io
import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Support `streamlit run`, `python -m streamlit run` and test harnesses that do
# not automatically add the script directory to sys.path.
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.config import (
    COMPLAINT_COLORS,
    DB_PATH,
    MODEL_NAME,
    NO_COMPLAINT,
    PRODUCT_CATEGORIES,
    SENTIMENT_COLORS,
    SENTIMENT_LABELS_ID,
    SENTIMENTS,
)
from src.database import database_overview, load_reviews
from src.etl_and_inference import (
    enrich_reviews,
    normalise_input_dataframe,
    read_csv_flexible,
)
from src.text_processing import (
    clean_text,
    detect_complaint_category,
    extract_negative_ngrams,
)

# ---------------------------------------------------------------------------
# Page config & design tokens
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VoC Command Center · Sentiment & Topic Intelligence",
    page_icon="◮",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0F172A"
SLATE = "#64748B"
BORDER = "#E5EAF3"
EMERALD = "#10B981"
CORAL = "#F43F5E"
BLUE = "#3B82F6"
AMBER = "#F59E0B"
VIOLET = "#8B5CF6"
MONTHS_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
MAX_UPLOAD_ROWS = 500

PLOT_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Inline code pada petunjuk upload dataset */
[data-testid="stSidebar"] code {
    background: #24365A !important;
    color: #6EE7B7 !important;
    border: 1px solid #334A70 !important;
    border-radius: 5px !important;
    padding: 2px 6px !important;
    font-size: 0.85em !important;
}
:root {
    --ink: #0F172A;
    --muted: #64748B;
    --border: #E5EAF3;
    --canvas: #F4F6FB;
    --surface: #FFFFFF;
    --emerald: #10B981;
    --coral: #F43F5E;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(1000px 460px at 8% -8%, rgba(59, 130, 246, 0.07), transparent 62%),
        radial-gradient(900px 420px at 100% 0%, rgba(16, 185, 129, 0.05), transparent 55%),
        #F4F6FB;
    color: var(--ink);
}

header[data-testid="stHeader"] {
    background: transparent;
    height: 0;
}

#MainMenu, footer { visibility: hidden; }

.block-container {
    padding-top: 1.15rem;
    padding-bottom: 3.5rem;
    max-width: 1500px;
}

/* ---------------------------------------------------------------- Sidebar */
[data-testid="stSidebar"] {
    background:
        radial-gradient(500px 280px at 10% 0%, rgba(59, 130, 246, 0.16), transparent 60%),
        linear-gradient(180deg, #0A1120 0%, #101B31 55%, #0A1120 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.7rem;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 0.25rem;
    padding-bottom: 1.5rem;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

[data-testid="stSidebar"] label {
    color: #94A3B8 !important;
    font-size: 0.69rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div,
[data-testid="stSidebar"] [data-baseweb="base-input"],
[data-testid="stSidebar"] [data-testid="stDateInput"] > div > div {
    background: #101C33 !important;
    border-color: #26375A !important;
    border-radius: 10px !important;
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] [data-baseweb="tag"] {
    background: #24365A !important;
    border-radius: 7px !important;
}

[data-testid="stSidebar"] [data-baseweb="tag"] span {
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] input {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #101C33;
    border: 1px dashed #2C4066;
    border-radius: 12px;
    padding: 0.7rem;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background: #1B2C4A;
    border: 1px solid #334A70;
}

[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: #0E192D;
    border: 1px solid #223252;
    border-radius: 12px;
}

[data-testid="stSidebar"] [data-testid="stExpander"] details summary {
    color: #E2E8F0;
}

[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button {
    width: 100%;
    background: #16243D;
    border: 1px solid #2A3D60;
    color: #E2E8F0;
    border-radius: 10px;
    font-size: 0.78rem;
    font-weight: 600;
    min-height: 2.35rem;
}

[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stDownloadButton > button:hover {
    border-color: #46608D;
    background: #1A2B48;
    color: #FFFFFF;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB, #3B82F6);
    border: none;
    color: #FFFFFF;
}

/* ----------------------------------------------------------- Main widgets */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid #D9E1EE;
    background: #FFFFFF;
    color: #0F172A;
    font-weight: 600;
    font-size: 0.84rem;
    min-height: 2.5rem;
    transition: all 0.16s ease;
    box-shadow: 0 1px 1px rgba(15, 23, 42, 0.02);
}

.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #B9C6DA;
    background: #F8FAFC;
    color: #0F172A;
    transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0F172A 0%, #1D3355 100%);
    border: none;
    color: #FFFFFF;
    box-shadow: 0 10px 22px -12px rgba(15, 23, 42, 0.65);
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #15213A 0%, #26456F 100%);
    color: #FFFFFF;
}

.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background: #FFFFFF !important;
    border-radius: 10px !important;
    border-color: #DCE3EF !important;
    color: #0F172A !important;
}

.stTextArea textarea {
    line-height: 1.6;
}

.stSelectbox [data-baseweb="select"] > div,
.stMultiSelect [data-baseweb="select"] > div {
    border-radius: 10px !important;
    border-color: #DCE3EF !important;
}

.stTextInput label, .stTextArea label, .stSelectbox label, .stSlider label,
.stDateInput label, .stMultiSelect label, .stFileUploader label {
    color: #475569 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: #EAEFF7;
    padding: 6px;
    border-radius: 13px;
    width: fit-content;
}

.stTabs [data-baseweb="tab"] {
    height: 2.35rem;
    padding: 0 1.1rem;
    border-radius: 9px;
    color: #64748B;
    font-weight: 600;
    font-size: 0.84rem;
    background: transparent;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: #FFFFFF;
    color: #0F172A;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none;
}

.stTabs [data-testid="stTabPanel"] {
    padding-top: 1.1rem;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E5EAF3 !important;
    border-radius: 18px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 16px 38px -32px rgba(15, 23, 42, 0.45);
    padding: 1.05rem 1.15rem !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E5EAF3;
    border-radius: 14px;
    overflow: hidden;
}

[data-testid="stPills"] button {
    border-radius: 999px !important;
    border: 1px solid #DCE3EF !important;
    background: #FFFFFF !important;
    color: #475569 !important;
    font-size: 0.76rem !important;
    padding: 0.25rem 0.7rem !important;
}

[data-testid="stPills"] button[aria-checked="true"] {
    background: #0F172A !important;
    border-color: #0F172A !important;
    color: #FFFFFF !important;
}

/* ------------------------------------------------------------------ Brand */
.brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 0.15rem 0 0.85rem 0;
}

.brand-logo {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: linear-gradient(145deg, #2563EB, #10B981);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 8px 20px -8px rgba(37, 99, 235, 0.8);
}

.brand-name {
    color: #FFFFFF;
    font-size: 0.95rem;
    font-weight: 800;
    letter-spacing: 0.14em;
    line-height: 1.2;
}

.brand-sub {
    color: #7C8BA5;
    font-size: 0.67rem;
    letter-spacing: 0.06em;
    margin-top: 2px;
}

.side-status {
    display: flex;
    align-items: center;
    gap: 7px;
    color: #7DD3A8;
    font-size: 0.7rem;
    font-weight: 500;
    margin-bottom: 1rem;
    padding: 0.45rem 0.6rem;
    background: rgba(16, 185, 129, 0.07);
    border: 1px solid rgba(16, 185, 129, 0.16);
    border-radius: 9px;
}

.pulse {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.13);
    display: inline-block;
    flex: 0 0 auto;
}

.side-label {
    color: #6E7E99;
    font-size: 0.63rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    margin: 1rem 0 0.55rem 0;
}

.side-dataset {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.75rem 0.8rem;
    margin-bottom: 0.25rem;
}

.side-dataset-label {
    color: #6E7E99;
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.side-dataset-name {
    color: #F1F5F9;
    font-size: 0.82rem;
    font-weight: 600;
    margin-top: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.side-dataset-meta {
    color: #8091AB;
    font-size: 0.68rem;
    margin-top: 3px;
}

.side-result {
    color: #94A3B8;
    font-size: 0.7rem;
    padding: 0.5rem 0.65rem;
    background: rgba(59, 130, 246, 0.08);
    border-left: 2px solid #3B82F6;
    border-radius: 4px 8px 8px 4px;
    margin: 0.2rem 0 0.6rem 0;
}

.side-footer {
    color: #64748B;
    font-size: 0.64rem;
    line-height: 1.6;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
    padding-top: 0.85rem;
    margin-top: 0.9rem;
}

.side-footer b { color: #94A3B8; font-weight: 600; }

/* ------------------------------------------------------------------- Hero */
.hero {
    position: relative;
    overflow: hidden;
    border-radius: 24px;
    padding: 30px 34px;
    margin-bottom: 1.15rem;
    background:
        radial-gradient(620px 280px at 88% 0%, rgba(59, 130, 246, 0.24), transparent 60%),
        radial-gradient(480px 240px at 62% 120%, rgba(16, 185, 129, 0.13), transparent 60%),
        linear-gradient(120deg, #0A1120 0%, #111E36 58%, #172845 100%);
    box-shadow: 0 30px 70px -36px rgba(15, 23, 42, 0.75);
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 30px;
}

.hero::before {
    content: '';
    position: absolute;
    width: 340px;
    height: 340px;
    right: -120px;
    top: -170px;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 50%;
}

.hero::after {
    content: '';
    position: absolute;
    width: 210px;
    height: 210px;
    right: -50px;
    top: -100px;
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 50%;
}

.hero-main { position: relative; z-index: 2; max-width: 790px; }

.hero-eyebrow {
    display: flex;
    align-items: center;
    gap: 9px;
    color: #93A4BF;
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.19em;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: clamp(1.9rem, 3vw, 2.85rem);
    font-weight: 800;
    letter-spacing: -0.045em;
    line-height: 1.08;
    margin: 0 0 12px 0;
}

.hero h1 span {
    background: linear-gradient(90deg, #6EE7B7, #7DD3FC);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #A7B5CB;
    font-size: 0.9rem;
    line-height: 1.65;
    margin: 0 0 17px 0;
    max-width: 650px;
}

.hero-chips { display: flex; flex-wrap: wrap; gap: 8px; }

.hero-chip {
    color: #C7D4E8;
    font-size: 0.7rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.09);
    padding: 5px 11px;
    border-radius: 999px;
}

.hero-chip b { color: #FFFFFF; font-weight: 700; }

.hero-side {
    position: relative;
    z-index: 2;
    width: 265px;
    flex: 0 0 265px;
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 17px;
    padding: 15px 16px;
    backdrop-filter: blur(9px);
}

.hero-side-label {
    color: #7E90AC;
    font-size: 0.58rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}

.hero-side-value {
    color: #FFFFFF;
    font-size: 0.86rem;
    font-weight: 700;
    margin: 5px 0 11px 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.hero-side-row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 6px 0;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
    color: #8FA0B9;
    font-size: 0.67rem;
}

.hero-side-row b { color: #DCE5F2; font-weight: 600; text-align: right; }

.hero-side-status {
    display: flex;
    align-items: center;
    gap: 7px;
    color: #6EE7B7;
    font-size: 0.66rem;
    font-weight: 600;
    margin-top: 9px;
    padding-top: 9px;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
}

/* -------------------------------------------------------------------- KPI */
.kpi-card {
    position: relative;
    overflow: hidden;
    background: #FFFFFF;
    border: 1px solid #E5EAF3;
    border-radius: 18px;
    padding: 18px 19px 16px 21px;
    min-height: 151px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 18px 38px -32px rgba(15, 23, 42, 0.5);
}

.kpi-card::before {
    content: '';
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    width: 4px;
    background: var(--accent);
}

.kpi-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
}

.kpi-label {
    color: #64748B;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    line-height: 1.35;
    max-width: 150px;
}

.kpi-icon {
    width: 33px;
    height: 33px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--accent);
    background: var(--accent-soft);
    flex: 0 0 auto;
}

.kpi-value {
    color: #0F172A;
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.045em;
    line-height: 1.15;
    margin: 13px 0 7px 0;
}

.kpi-value.small { font-size: 1.34rem; letter-spacing: -0.025em; line-height: 1.25; }

.kpi-foot {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
    color: #7C8BA5;
    font-size: 0.69rem;
    line-height: 1.45;
}

.delta {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    font-size: 0.65rem;
    font-weight: 700;
    padding: 3px 7px;
    border-radius: 999px;
    white-space: nowrap;
}

.delta.good { color: #047857; background: #D1FAE5; }
.delta.bad { color: #BE123C; background: #FFE4E6; }
.delta.neutral { color: #475569; background: #F1F5F9; }

/* ------------------------------------------------------------------ Layout */
.section-head {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    margin: 1.9rem 0 0.8rem 0;
}

.section-title-wrap { display: flex; align-items: center; gap: 12px; }

.section-num {
    width: 32px;
    height: 32px;
    border-radius: 10px;
    background: #0F172A;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    flex: 0 0 auto;
    box-shadow: 0 6px 14px -8px rgba(15, 23, 42, 0.8);
}

.section-head h2 {
    color: #0F172A;
    font-size: 1.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    margin: 0;
    line-height: 1.3;
}

.section-head p {
    color: #7C8BA5;
    font-size: 0.77rem;
    margin: 2px 0 0 0;
    line-height: 1.4;
}

.card-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 14px;
    margin-bottom: 0.35rem;
}

.card-title {
    color: #0F172A;
    font-size: 0.93rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    margin: 0;
}

.card-sub {
    color: #8492A8;
    font-size: 0.7rem;
    margin: 3px 0 0 0;
}

.mini-label {
    color: #8492A8;
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 5px;
}

/* ------------------------------------------------------------- Empty states */
.empty-card {
    background: #FFFFFF;
    border: 1px solid #E5EAF3;
    border-radius: 20px;
    padding: 3rem 2rem;
    text-align: center;
    box-shadow: 0 18px 40px -34px rgba(15, 23, 42, 0.45);
}

.empty-card h3 { color: #0F172A; font-size: 1.1rem; margin: 0 0 8px 0; }
.empty-card p { color: #7C8BA5; font-size: 0.84rem; margin: 0; }

/* ----------------------------------------------------------- Recommendation */
.brief {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(420px 180px at 95% 0%, rgba(59, 130, 246, 0.22), transparent 60%),
        linear-gradient(125deg, #0B1424 0%, #13223B 100%);
    border-radius: 20px;
    padding: 24px 26px;
    margin-bottom: 0.85rem;
    box-shadow: 0 24px 52px -34px rgba(15, 23, 42, 0.75);
}

.brief-label {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #7DD3B0;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.brief h3 {
    color: #FFFFFF;
    font-size: 1.18rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 9px 0;
}

.brief p {
    color: #B7C4D8;
    font-size: 0.82rem;
    line-height: 1.75;
    margin: 0;
    max-width: 1030px;
}

.brief b { color: #FFFFFF; font-weight: 700; }
.brief .hl { color: #6EE7B7; font-weight: 700; }

.rec-primary {
    background: #FFFFFF;
    border: 1px solid #E5EAF3;
    border-radius: 20px;
    padding: 22px 24px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 18px 40px -34px rgba(15, 23, 42, 0.5);
}

.rec-top {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 9px;
}

.priority {
    background: #0F172A;
    color: #FFFFFF;
    font-size: 0.58rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    padding: 4px 8px;
    border-radius: 6px;
}

.rec-cat {
    color: #F43F5E;
    background: #FFF1F2;
    border: 1px solid #FFE4E6;
    font-size: 0.66rem;
    font-weight: 700;
    padding: 4px 9px;
    border-radius: 999px;
}

.rec-count { color: #8492A8; font-size: 0.68rem; margin-left: auto; }

.rec-primary h3 {
    color: #0F172A;
    font-size: 1.16rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 4px 0 7px 0;
}

.rec-diagnosis {
    color: #64748B;
    font-size: 0.81rem;
    line-height: 1.65;
    margin: 0 0 14px 0;
}

.rec-meta {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 9px;
    margin: 0 0 15px 0;
}

.rec-meta-item {
    background: #F8FAFC;
    border: 1px solid #EDF1F7;
    border-radius: 10px;
    padding: 9px 10px;
}

.rec-meta-item span {
    display: block;
    color: #8492A8;
    font-size: 0.57rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    margin-bottom: 3px;
}

.rec-meta-item b { color: #1E293B; font-size: 0.71rem; font-weight: 700; }

.actions { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
.actions li { display: flex; gap: 9px; align-items: flex-start; }

.check {
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #D1FAE5;
    color: #047857;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
    margin-top: 1px;
}

.actions b { display: block; color: #1E293B; font-size: 0.74rem; font-weight: 700; margin-bottom: 1px; }
.actions span { display: block; color: #7C8BA5; font-size: 0.7rem; line-height: 1.5; }

.impact-line {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 15px;
    padding-top: 13px;
    border-top: 1px solid #EEF2F7;
}

.impact-pill {
    color: #475569;
    font-size: 0.66rem;
    font-weight: 600;
    background: #F1F5F9;
    border-radius: 999px;
    padding: 5px 9px;
}

.impact-pill b { color: #0F172A; }

.rec-mini {
    height: 100%;
    background: #FFFFFF;
    border: 1px solid #E5EAF3;
    border-radius: 16px;
    padding: 17px 18px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 14px 32px -30px rgba(15, 23, 42, 0.5);
}

.rec-mini .priority { background: #EEF2F7; color: #475569; }
.rec-mini h4 { color: #0F172A; font-size: 0.91rem; font-weight: 700; margin: 9px 0 5px 0; letter-spacing: -0.015em; }
.rec-mini p { color: #7C8BA5; font-size: 0.72rem; line-height: 1.55; margin: 0 0 10px 0; }
.rec-mini .action-mini { color: #475569; font-size: 0.7rem; line-height: 1.55; padding-left: 12px; position: relative; margin-top: 5px; }
.rec-mini .action-mini::before { content: '→'; position: absolute; left: 0; color: #10B981; font-weight: 700; }
.rec-mini .owner { color: #8492A8; font-size: 0.64rem; margin-top: 11px; padding-top: 9px; border-top: 1px solid #F1F5F9; }

/* --------------------------------------------------------------- AI tester */
.result-card { padding: 0.15rem 0.1rem 0.35rem 0.1rem; }

.result-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }

.sent-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    letter-spacing: 0.01efm;
}

.sent-badge.positive { background: #D1FAE5; color: #047857; }
.sent-badge.neutral { background: #EEF2F7; color: #475569; }
.sent-badge.negative { background: #FFE4E6; color: #BE123C; }

.confidence-pill {
    color: #475569;
    background: #F8FAFC;
    border: 1px solid #E8EDF5;
    font-size: 0.66rem;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 999px;
}

.result-headline {
    color: #0F172A;
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 8px 0;
}

.result-quote {
    color: #64748B;
    font-size: 0.78rem;
    line-height: 1.6;
    background: #F8FAFC;
    border-left: 3px solid #CBD5E1;
    border-radius: 0 8px 8px 0;
    padding: 9px 11px;
    margin: 0 0 14px 0;
}

.result-category {
    color: #1E293B;
    font-size: 0.85rem;
    font-weight: 700;
    margin: 0 0 8px 0;
}

.chip-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }

.chip {
    color: #475569;
    background: #F1F5F9;
    border: 1px solid #E8EDF5;
    font-size: 0.65rem;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 999px;
}

.normalized {
    color: #8492A8;
    font-size: 0.66rem;
    line-height: 1.55;
    background: #FCFDFF;
    border: 1px dashed #E2E8F0;
    border-radius: 8px;
    padding: 8px 9px;
    word-break: break-word;
}

.prob-list { display: grid; gap: 8px; margin-top: 0.3rem; }

.prob-row {
    display: grid;
    grid-template-columns: 62px 1fr 44px;
    align-items: center;
    gap: 9px;
}

.prob-label { color: #64748B; font-size: 0.68rem; font-weight: 600; }
.prob-track { height: 7px; background: #EEF2F7; border-radius: 999px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }
.prob-value { color: #1E293B; font-size: 0.67rem; font-weight: 700; text-align: right; }

.placeholder-panel {
    border: 1px dashed #DDE5F0;
    background: linear-gradient(180deg, #FBFCFE, #F7F9FD);
    border-radius: 15px;
    padding: 2.4rem 1.4rem;
    text-align: center;
}

.placeholder-panel h4 { color: #1E293B; font-size: 0.93rem; margin: 0 0 6px 0; }
.placeholder-panel p { color: #8492A8; font-size: 0.75rem; line-height: 1.6; margin: 0 auto; max-width: 310px; }

.model-note {
    color: #8492A8;
    font-size: 0.65rem;
    margin-top: 9px;
    text-align: center;
}

/* ---------------------------------------------------------------- Explorer */
.explorer-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 14px; margin-bottom: 0.7rem; }
.explorer-head h3 { color: #0F172A; font-size: 0.98rem; font-weight: 700; margin: 0 0 3px 0; }
.explorer-head p { color: #8492A8; font-size: 0.72rem; margin: 0; }

/* --------------------------------------------------------------- Responsive */
@media (max-width: 1080px) {
    .hero { flex-direction: column; align-items: stretch; padding: 25px; }
    .hero-side { width: 100%; flex: 1 1 auto; }
    .rec-meta { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 700px) {
    .block-container { padding-left: 0.8rem; padding-right: 0.8rem; }
    .hero { padding: 21px; border-radius: 19px; }
    .hero h1 { font-size: 1.75rem; }
    .kpi-card { min-height: 138px; }
    .kpi-value { font-size: 1.75rem; }
    .section-head h2 { font-size: 1.05rem; }
}
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def fmt_int(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:,.0f}".replace(",", ".")


def fmt_dec(value: float | None, decimals: int = 1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_date(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    timestamp = pd.Timestamp(value)
    return f"{timestamp.day} {MONTHS_ID[timestamp.month - 1]} {timestamp.year}"


def fmt_pct(value: float | None, decimals: int = 1) -> str:
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{fmt_dec(value, decimals)}%"


def esc(value: object) -> str:
    return html_lib.escape(str(value))


def hex_to_rgba(color: str, alpha: float) -> str:
    color = color.lstrip("#")
    red, green, blue = (int(color[index : index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"


def sentiment_label(value: str) -> str:
    return SENTIMENT_LABELS_ID.get(value, value.title())


def sentiment_badge(value: str) -> str:
    return f'<span class="sent-badge {esc(value)}">{esc(sentiment_label(value))}</span>'


def kpi_icon(name: str) -> str:
    icons = {
        "reviews": '<path d="M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4z"/>',
        "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
        "star": '<path d="m12 2 3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1Z"/>',
        "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    }
    return (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        + icons.get(name, icons["reviews"])
        + "</svg>"
    )


def check_icon() -> str:
    return (
        '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 4 4L19 6"/></svg>'
    )


def delta_chip(
    value: float | None,
    suffix: str = " pts",
    good_when: str = "down",
    decimals: int = 1,
) -> str:
    if value is None or pd.isna(value):
        return '<span class="delta neutral">—</span>'
    is_good = value <= 0 if good_when == "down" else value >= 0
    css_class = "good" if is_good else "bad"
    arrow = "▲" if value > 0.0001 else ("▼" if value < -0.0001 else "→")
    return (
        f'<span class="delta {css_class}">{arrow} {fmt_dec(abs(value), decimals)}{suffix}</span>'
    )


def kpi_card(
    label: str,
    value: str,
    foot: str,
    icon: str,
    accent: str,
    soft: str,
    small: bool = False,
) -> str:
    value_class = "kpi-value small" if small else "kpi-value"
    return f"""
    <div class="kpi-card" style="--accent:{accent}; --accent-soft:{soft};">
        <div class="kpi-head">
            <div class="kpi-label">{esc(label)}</div>
            <div class="kpi-icon">{kpi_icon(icon)}</div>
        </div>
        <div class="{value_class}">{value}</div>
        <div class="kpi-foot">{foot}</div>
    </div>
    """


def section_header(number: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="section-head">
            <div class="section-title-wrap">
                <div class="section-num">{esc(number)}</div>
                <div>
                    <h2>{esc(title)}</h2>
                    <p>{esc(subtitle)}</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_base(fig: go.Figure, height: int = 360, show_legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=18, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=11, color="#64748B"),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(size=10, color="#64748B"),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#E2E8F0",
            font=dict(color="#0F172A", size=11, family="Plus Jakarta Sans, Inter, sans-serif"),
        ),
        barcornerradius=4,
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="#E5EAF3",
        tickfont=dict(size=10, color="#8492A8"),
        title_font=dict(size=10, color="#8492A8"),
    )
    fig.update_yaxes(
        gridcolor="#EEF2F7",
        zeroline=False,
        tickfont=dict(size=10, color="#8492A8"),
        title_font=dict(size=10, color="#8492A8"),
        linecolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Cached IO / model
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def cached_reviews(db_path: str, mtime: float) -> pd.DataFrame:
    return load_reviews(db_path)


@st.cache_data(ttl=600, show_spinner=False)
def cached_ngrams(texts: tuple[str, ...], top_n: int = 12) -> pd.DataFrame:
    return extract_negative_ngrams(list(texts), top_n=top_n)


@st.cache_resource(show_spinner="Memuat model IndoRoBERTa (hanya sekali)...")
def get_engine():
    from src.sentiment import SentimentEngine

    return SentimentEngine(model_name=MODEL_NAME)


# ---------------------------------------------------------------------------
# Filtering & period metrics
# ---------------------------------------------------------------------------
def apply_filters(
    frame: pd.DataFrame,
    start_date: date,
    end_date: date,
    categories: list[str],
    sentiments: list[str],
    rating_range: tuple[int, int] | None,
    query: str,
) -> pd.DataFrame:
    if frame.empty:
        return frame

    mask = (frame["review_date"].dt.normalize() >= pd.Timestamp(start_date)) & (
        frame["review_date"].dt.normalize() <= pd.Timestamp(end_date)
    )
    if categories:
        mask &= frame["category"].isin(categories)
    if sentiments:
        mask &= frame["sentiment"].isin(sentiments)
    if rating_range is not None:
        low, high = rating_range
        mask &= frame["rating"].between(low, high) | frame["rating"].isna()

    filtered = frame.loc[mask].copy()
    if query.strip():
        term = query.strip()
        searchable = (
            filtered["original_text"].fillna("")
            + " "
            + filtered["product_name"].fillna("")
            + " "
            + filtered["category"].fillna("")
            + " "
            + filtered["complaint_category"].fillna("")
        )
        filtered = filtered[searchable.str.contains(term, case=False, regex=False, na=False)]

    return filtered.sort_values("review_date", ascending=False).reset_index(drop=True)


def period_metrics(frame: pd.DataFrame, end_date: date, days: int = 30) -> dict:
    """Compare the last ``days`` in the selected range with the prior window."""
    end = pd.Timestamp(end_date).normalize()
    recent_start = end - pd.Timedelta(days=days - 1)
    previous_end = recent_start - pd.Timedelta(days=1)
    previous_start = previous_end - pd.Timedelta(days=days - 1)

    recent = frame[
        (frame["review_date"].dt.normalize() >= recent_start)
        & (frame["review_date"].dt.normalize() <= end)
    ]
    previous = frame[
        (frame["review_date"].dt.normalize() >= previous_start)
        & (frame["review_date"].dt.normalize() <= previous_end)
    ]

    def rate(subset: pd.DataFrame) -> float | None:
        if subset.empty:
            return None
        return float((subset["sentiment"] == "negative").mean() * 100)

    def average(subset: pd.DataFrame) -> float | None:
        values = pd.to_numeric(subset["rating"], errors="coerce").dropna()
        return float(values.mean()) if not values.empty else None

    recent_rate = rate(recent)
    previous_rate = rate(previous)
    recent_rating = average(recent)
    previous_rating = average(previous)
    volume_delta = None
    if len(previous) >= 10:
        volume_delta = (len(recent) - len(previous)) / len(previous) * 100

    return {
        "recent_n": len(recent),
        "previous_n": len(previous),
        "negative_rate": recent_rate,
        "negative_delta": (
            recent_rate - previous_rate
            if recent_rate is not None and previous_rate is not None and len(previous) >= 10
            else None
        ),
        "avg_rating": recent_rating,
        "rating_delta": (
            recent_rating - previous_rating
            if recent_rating is not None and previous_rating is not None and len(previous) >= 10
            else None
        ),
        "volume_delta": volume_delta,
    }


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def build_trend_figure(frame: pd.DataFrame, granularity: str) -> go.Figure:
    frequency = "D" if granularity == "Harian" else "W-MON"
    work = frame.copy()
    work["period"] = work["review_date"].dt.to_period(frequency).dt.start_time
    pivot = (
        work.pivot_table(index="period", columns="sentiment", values="review_uid", aggfunc="count")
        .reindex(columns=list(SENTIMENTS), fill_value=0)
        .fillna(0)
    )
    if pivot.empty:
        return plotly_base(go.Figure(), height=350)

    full_index = pd.date_range(pivot.index.min(), pivot.index.max(), freq=frequency)
    pivot = pivot.reindex(full_index, fill_value=0)
    totals = pivot.sum(axis=1).replace(0, np.nan)
    negative_rate = (pivot["negative"] / totals * 100).fillna(0)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fill_alpha = {"positive": 0.34, "neutral": 0.26, "negative": 0.36}
    for sentiment in ("positive", "neutral", "negative"):
        fig.add_trace(
            go.Scatter(
                x=pivot.index,
                y=pivot[sentiment],
                name=sentiment_label(sentiment),
                mode="lines",
                line=dict(width=1.3, color=SENTIMENT_COLORS[sentiment]),
                fill="tozeroy" if sentiment == "positive" else "tonexty",
                fillcolor=hex_to_rgba(SENTIMENT_COLORS[sentiment], fill_alpha[sentiment]),
                stackgroup="sentiment",
                customdata=totals.fillna(0).astype(int),
                hovertemplate=(
                    f"<b>{sentiment_label(sentiment)}</b>: %{{y:,.0f}} ulasan"
                    "<extra></extra>"
                ),
            ),
            secondary_y=False,
        )

    fig.add_trace(
        go.Scatter(
            x=pivot.index,
            y=negative_rate,
            name="Negative rate",
            mode="lines+markers",
            line=dict(width=2.3, color=NAVY),
            marker=dict(size=4.5, color=NAVY, line=dict(width=1, color="#FFFFFF")),
            customdata=np.stack([negative_rate, totals.fillna(0)], axis=-1),
            hovertemplate="<b>Negative rate</b>: %{y:.1f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    max_rate = max(35.0, float(negative_rate.max()) * 1.35)
    fig.update_layout(
        barmode="stack",
        hovermode="x unified",
        bargap=0.08,
        legend=dict(traceorder="normal"),
    )
    plotly_base(fig, height=355)
    fig.update_yaxes(title_text="Volume ulasan", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(
        title_text="Negative rate",
        secondary_y=True,
        range=[0, max_rate],
        ticksuffix="%",
        showgrid=False,
    )

    start, end = pivot.index.min(), pivot.index.max()
    if (end - start).days > 45:
        fig.add_vrect(
            x0=end - pd.Timedelta(days=29),
            x1=end,
            fillcolor=hex_to_rgba(BLUE, 0.035),
            line_width=0,
            layer="below",
        )
        fig.add_annotation(
            x=end - pd.Timedelta(days=15),
            y=1.0,
            yref="paper",
            text="30 hari terakhir",
            showarrow=False,
            font=dict(size=9, color="#94A3B8"),
            yshift=8,
        )
    fig.update_layout(hoverlabel=dict(namelength=-1))
    return fig


def build_category_figure(frame: pd.DataFrame, mode: str) -> go.Figure:
    grouped = (
        frame.groupby(["category", "sentiment"]).size().unstack(fill_value=0)
        .reindex(columns=list(SENTIMENTS), fill_value=0)
    )
    for sentiment in SENTIMENTS:
        if sentiment not in grouped.columns:
            grouped[sentiment] = 0
    grouped["total"] = grouped[list(SENTIMENTS)].sum(axis=1)
    grouped = grouped.sort_values(["negative", "total"], ascending=[False, False])

    if mode == "Persentase":
        values = grouped[list(SENTIMENTS)].div(grouped["total"].replace(0, np.nan), axis=0) * 100
        values = values.fillna(0)
        x_axis_title = "Proporsi (%)"
        max_value = 100
    else:
        values = grouped[list(SENTIMENTS)]
        x_axis_title = "Jumlah ulasan"
        max_value = max(1, int(values.sum(axis=1).max()) * 1.08)

    fig = go.Figure()
    for sentiment in SENTIMENTS:
        text_values = [
            f"{value:.0f}%" if value >= 9 else "" for value in values[sentiment].tolist()
        ]
        fig.add_trace(
            go.Bar(
                y=grouped.index,
                x=values[sentiment],
                name=sentiment_label(sentiment),
                orientation="h",
                marker=dict(color=SENTIMENT_COLORS[sentiment], line=dict(width=0)),
                text=text_values if mode == "Persentase" else None,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(size=9, color="#FFFFFF"),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    + sentiment_label(sentiment)
                    + ": %{x:,.0f}"
                    + ("%" if mode == "Persentase" else " ulasan")
                    + "<extra></extra>"
                ),
            )
        )

    plotly_base(fig, height=max(300, 62 * len(grouped) + 76))
    fig.update_layout(barmode="stack", bargap=0.32)
    fig.update_xaxes(title_text=x_axis_title, range=[0, max_value])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=10, color="#334155"))
    return fig


def build_ngram_figure(ngrams: pd.DataFrame) -> go.Figure:
    if ngrams.empty:
        return plotly_base(go.Figure(), height=340, show_legend=False)
    data = ngrams.head(12).iloc[::-1]
    max_freq = max(1, int(data["frequency"].max()))
    fig = go.Figure(
        go.Bar(
            x=data["frequency"],
            y=data["ngram"],
            orientation="h",
            marker=dict(
                color=data["score"],
                colorscale=[[0, "#FDA4AF"], [0.55, "#FB7185"], [1, "#BE123C"]],
                showscale=False,
                line=dict(width=0),
            ),
            text=[f"×{int(value)}" for value in data["frequency"]],
            textposition="outside",
            textfont=dict(size=9, color="#64748B"),
            customdata=np.stack([data["score"], data["n_words"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>Frekuensi: %{x} ulasan<br>"
                "TF-IDF: %{customdata[0]:.3f}<extra></extra>"
            ),
        )
    )
    plotly_base(fig, height=360, show_legend=False)
    fig.update_layout(margin=dict(l=6, r=44, t=10, b=6))
    fig.update_xaxes(title_text="Frekuensi kemunculan", range=[0, max_freq * 1.18])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=9.5, color="#334155"))
    return fig


SHORT_COMPLAINT = {
    "Logistik & Pengiriman": "Logistik",
    "Kualitas Produk": "Kualitas",
    "Kemasan & Kerusakan": "Kemasan",
    "Layanan Pelanggan": "Layanan",
    "Harga & Promo": "Harga",
    "Lainnya": "Lainnya",
}


def build_complaint_figure(frame: pd.DataFrame) -> go.Figure:
    negative = frame[frame["sentiment"] == "negative"]
    counts = (
        negative.loc[negative["complaint_category"] != NO_COMPLAINT, "complaint_category"]
        .value_counts()
        .head(7)
    )
    if counts.empty:
        return plotly_base(go.Figure(), height=340, show_legend=False)

    labels = [SHORT_COMPLAINT.get(category, category) for category in counts.index]
    colors = [COMPLAINT_COLORS.get(category, "#94A3B8") for category in counts.index]
    total = int(counts.sum())
    fig = go.Figure(
        go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.63,
            sort=False,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="none",
            hovertemplate="<b>%{label}</b><br>%{value} keluhan · %{percent}<extra></extra>",
            showlegend=True,
        )
    )
    plotly_base(fig, height=345)
    fig.update_layout(
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            x=1.0,
            xanchor="left",
            font=dict(size=9.5, color="#475569"),
            itemwidth=30,
        ),
        margin=dict(l=4, r=118, t=12, b=8),
        annotations=[
            dict(
                text=f"<b>{total}</b><br><span style='font-size:9px;color:#8492A8'>keluhan</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=22, color="#0F172A", family="Plus Jakarta Sans"),
            )
        ],
    )
    return fig


def build_gauge(confidence: float, sentiment: str) -> go.Figure:
    color = SENTIMENT_COLORS.get(sentiment, BLUE)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number=dict(
                suffix="%",
                font=dict(size=30, color="#0F172A", family="Plus Jakarta Sans"),
            ),
            gauge=dict(
                axis=dict(
                    range=[0, 100],
                    tickwidth=0,
                    tickfont=dict(size=8, color="#A0AEC0"),
                    tickvals=[0, 25, 50, 75, 100],
                ),
                bar=dict(color=color, thickness=0.3),
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                steps=[
                    dict(range=[0, 50], color="#F8FAFC"),
                    dict(range=[50, 75], color="#F1F5F9"),
                    dict(range=[75, 100], color="#E9EEF5"),
                ],
                threshold=dict(
                    line=dict(color=color, width=2),
                    thickness=0.8,
                    value=confidence * 100,
                ),
            ),
        )
    )
    fig.update_layout(
        height=180,
        margin=dict(l=16, r=16, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif"),
    )
    return fig


# ---------------------------------------------------------------------------
# Business recommendation engine
# ---------------------------------------------------------------------------
PLAYBOOK: dict[str, dict] = {
    "Logistik & Pengiriman": {
        "title": "Perkuat SLA pengiriman dan mitigasi keterlambatan",
        "actions": [
            ("Audit performa ekspedisi", "Bandingkan on-time delivery, paket tertahan, dan contact rate per kurir dalam 30 hari terakhir."),
            ("Notifikasi proaktif saat SLA berisiko", "Kirim update otomatis ketika paket melewati estimasi, sertakan opsi kompensasi ongkir."),
            ("Daily stale-package sweep", "Escalate paket tanpa update lebih dari 48 jam ke PIC ekspedisi sebelum menjadi komplain publik."),
        ],
        "owner": "Operations & Supply Chain",
        "timeline": "7–14 hari",
        "impact": "Estimasi penurunan tiket logistik 25–35%",
        "kpi": "On-time delivery ≥ 95%",
    },
    "Kualitas Produk": {
        "title": "Tutup celah quality control sebelum barang dikirim",
        "actions": [
            ("Sampling QC per SKU dan batch", "Tetapkan acceptance criteria dan dokumentasi foto/video sebelum packing."),
            ("Audit supplier dengan defect tertinggi", "Prioritaskan supplier penyumbang cacat, sepakati corrective action dan retur batch."),
            ("Selaraskan foto, deskripsi, dan ukuran", "Kurangi mismatch ekspektasi dengan size chart serta foto detail yang akurat."),
        ],
        "owner": "Quality Assurance & Merchandising",
        "timeline": "14–30 hari",
        "impact": "Estimasi penurunan keluhan kualitas 20–30%",
        "kpi": "Defect rate < 2%",
    },
    "Kemasan & Kerusakan": {
        "title": "Redesain standar packaging untuk produk rentan",
        "actions": [
            ("Uji drop test per kategori produk", "Validasi ketahanan kemasan sebelum dipakai massal, khusus produk kaca dan elektronik."),
            ("Standarkan double-layer protection", "Wajibkan bubble wrap, corner pad, dan segel untuk SKU fragile."),
            ("Foto bukti packing di fulfillment", "Simpan bukti packing sebagai dasar klaim kerusakan dan audit internal."),
        ],
        "owner": "Fulfillment & Warehouse",
        "timeline": "10–21 hari",
        "impact": "Estimasi penurunan kerusakan transit 30%",
        "kpi": "Transit damage rate < 1%",
    },
    "Layanan Pelanggan": {
        "title": "Percepat respons dan eskalasi komplain pelanggan",
        "actions": [
            ("SLA first response < 2 jam", "Terapkan routing otomatis dan ownership tiket hingga tuntas."),
            ("Perjelas alur refund dan garansi", "Publikasikan syarat, estimasi waktu, dan PIC agar tidak berbelit."),
            ("Coaching empati untuk tim CS", "Latih penanganan komplain dengan empati, bahasa netral, dan resolusi konkret."),
        ],
        "owner": "Customer Experience",
        "timeline": "7–14 hari",
        "impact": "Estimasi CSAT +10–15 poin dan komplain berulang −20%",
        "kpi": "First response < 2 jam",
    },
    "Harga & Promo": {
        "title": "Buat kebijakan harga dan promo yang transparan",
        "actions": [
            ("Audit mismatch harga checkout", "Selaraskan harga halaman produk, keranjang, dan biaya tambahan."),
            ("Sederhanakan syarat voucher", "Tampilkan syarat utama sebelum checkout dan validasi otomatis agar tidak gagal."),
            ("Aktifkan price protection 7 hari", "Kurangi rasa tidak adil ketika harga turun setelah pembelian."),
        ],
        "owner": "Pricing & Growth",
        "timeline": "14–30 hari",
        "impact": "Estimasi konversi +3–5% dan keluhan harga −15%",
        "kpi": "Promo complaint rate < 2%",
    },
    "Lainnya": {
        "title": "Urai tema keluhan yang belum terklasifikasi",
        "actions": [
            ("Review manual sampel keluhan", "Baca 30–50 ulasan berlabel Lainnya untuk menemukan pola baru."),
            ("Perluas taksonomi keluhan", "Tambahkan aturan atau label kategori yang relevan dengan model bisnis."),
            ("Validasi dengan tim frontline", "Cocokkan temuan dengan tiket CS dan alasan retur aktual."),
        ],
        "owner": "Insights & CX",
        "timeline": "14 hari",
        "impact": "Estimasi cakupan klasifikasi +10–20%",
        "kpi": "Unclassified rate < 10%",
    },
}

ACTION_IMPACT = {
    "Logistik & Pengiriman": "Retensi pelanggan & rating seller",
    "Kualitas Produk": "Retensi & biaya retur",
    "Kemasan & Kerusakan": "Biaya replacement & refund",
    "Layanan Pelanggan": "CSAT & efisiensi handling",
    "Harga & Promo": "Konversi & margin",
    "Lainnya": "Visibilitas insight",
}


def category_signals(frame: pd.DataFrame, category: str, top_n: int = 4) -> list[str]:
    subset = frame[
        (frame["sentiment"] == "negative") & (frame["complaint_category"] == category)
    ]
    counter: Counter[str] = Counter()
    for row in subset["matched_keywords"].fillna(""):
        for keyword in str(row).split(","):
            keyword = keyword.strip()
            if keyword:
                counter[keyword] += 1
    return [keyword for keyword, _ in counter.most_common(top_n)]


def action_list_html(actions: list[tuple[str, str]], limit: int | None = None) -> str:
    items = actions[:limit] if limit else actions
    return "".join(
        f'<li><span class="check">{check_icon()}</span><div><b>{esc(title)}</b><span>{esc(detail)}</span></div></li>'
        for title, detail in items
    )


def build_primary_recommendation(
    category: str,
    count: int,
    share: float,
    total_negative: int,
    signals: list[str],
    top_ngram: str,
    is_top: bool = True,
) -> str:
    playbook = PLAYBOOK.get(category, PLAYBOOK["Lainnya"])
    evidence = " · ".join(signals[:3]) if signals else (top_ngram or "Pola belum spesifik")
    priority_label = "PRIORITAS #1" if is_top else "PRIORITAS"
    diagnosis = (
        f"Kategori ini menyumbang {fmt_pct(share)} dari {fmt_int(total_negative)} keluhan negatif. "
        f"Sinyal yang paling sering muncul: {evidence}. Tanpa intervensi, pola ini berisiko "
        f"menurunkan repeat purchase dan rating toko."
    )
    return f"""
    <div class="rec-primary">
        <div class="rec-top">
            <span class="priority">{priority_label}</span>
            <span class="rec-cat">{esc(category)}</span>
            <span class="rec-count">{fmt_int(count)} keluhan · {fmt_pct(share)}</span>
        </div>
        <h3>{esc(playbook['title'])}</h3>
        <p class="rec-diagnosis">{esc(diagnosis)}</p>
        <div class="rec-meta">
            <div class="rec-meta-item"><span>Owner</span><b>{esc(playbook['owner'])}</b></div>
            <div class="rec-meta-item"><span>Timeline</span><b>{esc(playbook['timeline'])}</b></div>
            <div class="rec-meta-item"><span>Estimasi dampak</span><b>{esc(playbook['impact'])}</b></div>
            <div class="rec-meta-item"><span>KPI</span><b>{esc(playbook['kpi'])}</b></div>
        </div>
        <ul class="actions">{action_list_html(playbook['actions'])}</ul>
        <div class="impact-line">
            <span class="impact-pill">Business lever · <b>{esc(ACTION_IMPACT.get(category, 'Customer experience'))}</b></span>
            <span class="impact-pill">Evidence · <b>{esc(evidence)}</b></span>
        </div>
    </div>
    """


def build_compact_recommendation(category: str, count: int, share: float) -> str:
    playbook = PLAYBOOK.get(category, PLAYBOOK["Lainnya"])
    first_actions = "".join(
        f'<div class="action-mini">{esc(title)}</div>' for title, _ in playbook["actions"][:2]
    )
    return f"""
    <div class="rec-mini">
        <div class="rec-top" style="margin-bottom:2px;">
            <span class="priority">NEXT</span>
            <span class="rec-cat" style="margin-left:auto;">{fmt_int(count)} keluhan</span>
        </div>
        <h4>{esc(playbook['title'])}</h4>
        <p>{esc(category)} · {fmt_pct(share)} dari keluhan negatif.</p>
        {first_actions}
        <div class="owner">Owner · {esc(playbook['owner'])} &nbsp;|&nbsp; {esc(playbook['timeline'])}</div>
    </div>
    """


# ---------------------------------------------------------------------------
# App data bootstrap
# ---------------------------------------------------------------------------
if not DB_PATH.exists():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-main">
                <div class="hero-eyebrow"><span class="pulse"></span> SETUP REQUIRED</div>
                <h1>Database analitik <span>belum tersedia.</span></h1>
                <p>Jalankan pipeline ETL sekali untuk membuat database SQLite, menjalankan inferensi
                IndoRoBERTa, dan mengisi dashboard dengan data ulasan.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code("python src/etl_and_inference.py", language="bash")
    st.info(
        "Pipeline akan membuat data sintetis 360 ulasan bila tidak ada dataset Kaggle, "
        "lalu menyimpannya ke `data/voc_analytics.db`."
    )
    st.stop()

DB_MTIME = DB_PATH.stat().st_mtime
db_reviews = cached_reviews(str(DB_PATH), DB_MTIME)
overview = database_overview(DB_PATH)

if db_reviews.empty:
    st.error("Tabel `processed_reviews` kosong. Jalankan ulang `python src/etl_and_inference.py`.")
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-logo">
                <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF"
                     stroke-width="2.1" stroke-linecap="round">
                    <path d="M4 14v3"/><path d="M8 9v8"/><path d="M12 5v14"/>
                    <path d="M16 10v6"/><path d="M20 12v3"/>
                </svg>
            </div>
            <div>
                <div class="brand-name">VOC LAB</div>
                <div class="brand-sub">Intelligence Studio</div>
            </div>
        </div>
        <div class="side-status"><span class="pulse"></span> Live analytics workspace</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Data workspace</div>', unsafe_allow_html=True)

    with st.expander("Unggah dataset CSV", expanded=False):
        st.caption(
            "Wajib memiliki kolom teks ulasan (`review_text`, `text`, `review`, atau `ulasan`). "
            "Kolom opsional: `rating`, `review_date`, `category`, `product_name`."
        )
        uploaded = st.file_uploader(
            "Pilih file CSV",
            type=["csv"],
            key="voc_uploader",
            label_visibility="collapsed",
        )

        template = pd.DataFrame(
            {
                "review_text": [
                    "Packing rapi, barang original, pengiriman cepat. Puas banget!",
                    "Pesanan sudah 9 hari belum sampai, resi tidak ada update.",
                    "Produk sesuai deskripsi, tapi dusnya sedikit penyok.",
                ],
                "rating": [5, 1, 3],
                "review_date": [
                    (pd.Timestamp.today() - pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                    (pd.Timestamp.today() - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                    (pd.Timestamp.today() - pd.Timedelta(days=12)).strftime("%Y-%m-%d"),
                ],
                "category": ["Elektronik", "Fashion", "Skincare"],
                "product_name": ["TWS Bluetooth", "Sepatu Sneakers", "Serum Niacinamide"],
            }
        ).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Unduh template CSV",
            data=template,
            file_name="template_voc_reviews.csv",
            mime="text/csv",
            width="stretch",
            key="template_download",
        )

        if uploaded is not None:
            payload = uploaded.getvalue()
            digest = hashlib.md5(payload).hexdigest()
            if st.session_state.get("upload_digest") != digest:
                st.session_state["upload_digest"] = digest
                st.session_state["upload_error"] = None
                st.session_state["upload_ready"] = None
                try:
                    raw_upload = read_csv_flexible(io.BytesIO(payload))
                    prepared = normalise_input_dataframe(raw_upload, uploaded.name)
                    st.session_state["upload_total"] = len(prepared)
                    st.session_state["upload_ready"] = prepared.head(MAX_UPLOAD_ROWS).copy()
                    st.session_state["upload_filename"] = uploaded.name
                except Exception as exc:
                    st.session_state["upload_error"] = str(exc)

            if st.session_state.get("upload_error"):
                st.error(st.session_state["upload_error"], icon="⚠️")
            elif st.session_state.get("upload_ready") is not None:
                ready = st.session_state["upload_ready"]
                total_upload = st.session_state.get("upload_total", len(ready))
                st.success(f"{fmt_int(total_upload)} ulasan valid terbaca.")
                if total_upload > MAX_UPLOAD_ROWS:
                    st.caption(
                        f"Analisis interaktif dibatasi {MAX_UPLOAD_ROWS} baris pertama. "
                        "Gunakan CLI untuk dataset penuh."
                    )
                preview_columns = [
                    column
                    for column in ["review_date", "category", "rating", "original_text"]
                    if column in ready.columns
                ]
                st.dataframe(
                    ready[preview_columns].head(5),
                    hide_index=True,
                    height=178,
                    width="stretch",
                )
                if st.button("Analisis dataset ini", type="primary", width="stretch"):
                    with st.spinner("Membersihkan teks dan menjalankan IndoRoBERTa..."):
                        engine = get_engine()
                        enriched = enrich_reviews(
                            ready, engine=engine, batch_size=16, show_progress=False
                        )
                    enriched["review_date"] = pd.to_datetime(
                        enriched["review_date"], errors="coerce"
                    )
                    enriched = (
                        enriched.dropna(subset=["review_date"])
                        .reset_index(drop=True)
                    )
                    if enriched.empty:
                        st.error(
                            "Tidak ada ulasan dengan tanggal valid setelah pemrosesan.",
                            icon="⚠️",
                        )
                        st.stop()
                    st.session_state["custom_reviews"] = enriched
                    st.session_state["custom_source"] = st.session_state.get(
                        "upload_filename", uploaded.name
                    )
                    st.session_state["live_result"] = None
                    st.rerun()

    custom_reviews = st.session_state.get("custom_reviews")
    custom_source = st.session_state.get("custom_source")

    if custom_reviews is not None:
        if st.button("Kembali ke data sampel", width="stretch", key="reset_custom"):
            for state_key in (
                "custom_reviews", "custom_source", "live_result", "upload_ready",
                "upload_digest", "upload_error",
            ):
                st.session_state.pop(state_key, None)
            st.rerun()

    if custom_reviews is not None:
        active_frame = custom_reviews.copy()
        active_name = custom_source or "Uploaded dataset"
        dataset_meta = f"CSV upload · {fmt_int(len(active_frame))} ulasan"
        active_token = "custom_" + hashlib.md5(
            f"{active_name}-{len(active_frame)}-{active_frame['review_date'].max()}".encode()
        ).hexdigest()[:8]
    else:
        active_frame = db_reviews.copy()
        active_name = "Synthetic e-commerce reviews"
        dataset_meta = f"SQLite · {fmt_int(len(active_frame))} ulasan"
        active_token = "sample"

    st.markdown(
        f"""
        <div class="side-dataset">
            <div class="side-dataset-label">Dataset aktif</div>
            <div class="side-dataset-name">{esc(active_name)}</div>
            <div class="side-dataset-meta">{esc(dataset_meta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Filters</div>', unsafe_allow_html=True)

    min_date = active_frame["review_date"].min().date()
    max_date = active_frame["review_date"].max().date()
    selected_dates = st.date_input(
        "Rentang tanggal",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        format="DD/MM/YYYY",
        key=f"date_range_{active_token}",
    )
    if isinstance(selected_dates, (tuple, list)):
        if len(selected_dates) == 2:
            start_date, end_date = selected_dates
        elif len(selected_dates) == 1:
            start_date = end_date = selected_dates[0]
        else:
            start_date, end_date = min_date, max_date
    else:
        start_date = end_date = selected_dates
    if start_date > end_date:
        start_date, end_date = end_date, start_date

    category_options = sorted(active_frame["category"].dropna().unique().tolist())
    if not category_options:
        category_options = list(PRODUCT_CATEGORIES)
    selected_categories = st.multiselect(
        "Kategori produk",
        options=category_options,
        default=category_options,
        key=f"categories_{active_token}",
    )

    selected_sentiments = st.multiselect(
        "Tingkat sentimen",
        options=list(SENTIMENTS),
        default=list(SENTIMENTS),
        format_func=sentiment_label,
        key=f"sentiments_{active_token}",
    )

    rating_range = None
    valid_ratings = pd.to_numeric(active_frame["rating"], errors="coerce").dropna()
    if not valid_ratings.empty:
        rating_min = int(max(1, np.floor(valid_ratings.min())))
        rating_max = int(min(5, np.ceil(valid_ratings.max())))
        if rating_min < rating_max:
            rating_range = st.slider(
                "Rentang rating",
                min_value=1,
                max_value=5,
                value=(rating_min, rating_max),
                key=f"rating_{active_token}",
            )
        else:
            rating_range = (rating_min, rating_max)
            st.caption(f"Semua ulasan memiliki rating {rating_min}.")

    search_query = st.text_input(
        "Cari kata kunci",
        placeholder="mis. pengiriman, breakout, refund",
        key=f"search_{active_token}",
    )

    filtered_reviews = apply_filters(
        active_frame,
        start_date,
        end_date,
        selected_categories,
        selected_sentiments,
        rating_range,
        search_query,
    )

    st.markdown(
        f'<div class="side-result"><b>{fmt_int(len(filtered_reviews))}</b> ulasan cocok dengan filter aktif</div>',
        unsafe_allow_html=True,
    )

    last_run_label = "—"
    if overview.get("last_run"):
        try:
            last_run_label = pd.Timestamp(overview["last_run"]).tz_convert(None).strftime("%d/%m/%Y %H:%M")
        except Exception:
            last_run_label = str(overview["last_run"])[:16]
    st.markdown(
        f"""
        <div class="side-footer">
            <b>Pipeline status</b><br/>
            {fmt_int(overview.get('rows', 0))} baris · {overview.get('size_mb', 0)} MB<br/>
            Run terakhir · {esc(last_run_label)}<br/><br/>
            Sentiment · IndoRoBERTa 3-class<br/>
            Topics · TF-IDF bigram & trigram
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Filtered dataset guard + hero
# ---------------------------------------------------------------------------
if filtered_reviews.empty:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-main">
                <div class="hero-eyebrow"><span class="pulse"></span> VOICE OF CUSTOMER INTELLIGENCE</div>
                <h1>Voice of Customer <span>Command Center</span></h1>
                <p>Sentiment, root causes, and prioritized actions from every customer review.</p>
            </div>
        </div>
        <div class="empty-card">
            <h3>Tidak ada ulasan pada filter ini</h3>
            <p>Longgarkan rentang tanggal, pilih lebih banyak kategori atau sentimen, lalu coba lagi.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

negative_frame = filtered_reviews[filtered_reviews["sentiment"] == "negative"]
negative_count_total = len(negative_frame)
negative_rate = negative_count_total / len(filtered_reviews) * 100 if len(filtered_reviews) else 0.0
avg_rating = pd.to_numeric(filtered_reviews["rating"], errors="coerce").mean()

complaint_counts_all = (
    negative_frame.loc[negative_frame["complaint_category"] != NO_COMPLAINT, "complaint_category"]
    .value_counts()
)
top_complaint = complaint_counts_all.index[0] if not complaint_counts_all.empty else None
top_complaint_count = int(complaint_counts_all.iloc[0]) if top_complaint else 0
top_complaint_share = (
    top_complaint_count / negative_count_total * 100 if negative_count_total else 0.0
)

metrics = period_metrics(filtered_reviews, end_date, days=30)
filtered_products = filtered_reviews["product_name"].replace("", np.nan).dropna().nunique()

hero_chips = (
    f'<span class="hero-chip"><b>{fmt_int(len(filtered_reviews))}</b> ulasan terfilter</span>'
    f'<span class="hero-chip"><b>{fmt_int(negative_count_total)}</b> keluhan negatif</span>'
    f'<span class="hero-chip"><b>{fmt_int(filtered_reviews["category"].nunique())}</b> kategori produk</span>'
)
period_label = (
    fmt_date(filtered_reviews["review_date"].min())
    + " – "
    + fmt_date(filtered_reviews["review_date"].max())
)
st.markdown(
    f"""
    <section class="hero">
        <div class="hero-main">
            <div class="hero-eyebrow"><span class="pulse"></span> EXECUTIVE CUSTOMER INTELLIGENCE</div>
            <h1>Voice of Customer <span>Command Center</span></h1>
            <p>Ubah ribuan ulasan menjadi sentimen yang terukur, akar masalah yang jelas, dan
            rekomendasi prioritas yang bisa langsung dieksekusi tim.</p>
            <div class="hero-chips">{hero_chips}</div>
        </div>
        <div class="hero-side">
            <div class="hero-side-label">Active dataset</div>
            <div class="hero-side-value">{esc(active_name)}</div>
            <div class="hero-side-row"><span>Periode</span><b>{esc(period_label)}</b></div>
            <div class="hero-side-row"><span>Sentiment model</span><b>IndoRoBERTa</b></div>
            <div class="hero-side-row"><span>Topik</span><b>TF-IDF 2–3 gram</b></div>
            <div class="hero-side-status"><span class="pulse"></span> Pipeline healthy · siap dianalisis</div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Section 1 — Executive KPIs
# ---------------------------------------------------------------------------
section_header(
    "01",
    "Executive overview",
    "Ringkasan performa pelanggan pada filter yang sedang aktif.",
)

total_card = kpi_card(
    "Total ulasan teranalisis",
    fmt_int(len(filtered_reviews)),
    (
        delta_chip(metrics["volume_delta"], suffix="%", good_when="up")
        + f"<span>volume 30 hari</span>"
        if metrics["volume_delta"] is not None
        else f"<span>{fmt_int(filtered_products)} produk · {fmt_int(filtered_reviews['category'].nunique())} kategori</span>"
    ),
    "reviews",
    BLUE,
    "#DBEAFE",
)

negative_card = kpi_card(
    "Tingkat keluhan",
    fmt_pct(negative_rate),
    (
        delta_chip(metrics["negative_delta"], suffix=" pts", good_when="down")
        + "<span>vs 30 hari sebelumnya</span>"
        if metrics["negative_delta"] is not None
        else f"<span>{fmt_int(negative_count_total)} ulasan negatif</span>"
    ),
    "alert",
    CORAL,
    "#FFE4E6",
)

rating_card = kpi_card(
    "Rata-rata rating",
    fmt_dec(avg_rating, 2) if not pd.isna(avg_rating) else "—",
    (
        delta_chip(metrics["rating_delta"], suffix="", good_when="up", decimals=2)
        + "<span>bintang · vs 30 hari sebelumnya</span>"
        if metrics["rating_delta"] is not None
        else "<span>skala 1–5 dari ulasan terfilter</span>"
    ),
    "star",
    AMBER,
    "#FEF3C7",
)

top_pain_card = kpi_card(
    "Top pain point",
    esc(top_complaint) if top_complaint else "Tidak ada keluhan",
    (
        f"<span>{fmt_int(top_complaint_count)} keluhan · <b style='color:#BE123C'>{fmt_pct(top_complaint_share)}</b> dari negatif</span>"
        if top_complaint
        else "<span>Tidak ada ulasan negatif pada filter ini</span>"
    ),
    "target",
    VIOLET,
    "#EDE9FE",
    small=True,
)

cols = st.columns(4, gap="medium")
with cols[0]:
    st.markdown(total_card, unsafe_allow_html=True)
with cols[1]:
    st.markdown(negative_card, unsafe_allow_html=True)
with cols[2]:
    st.markdown(rating_card, unsafe_allow_html=True)
with cols[3]:
    st.markdown(top_pain_card, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Section 2 — Diagnostic analytics
# ---------------------------------------------------------------------------
section_header(
    "02",
    "Diagnostic analytics",
    "Tren sentimen, komposisi kategori, dan akar masalah dari suara pelanggan.",
)

with st.container(border=True):
    head_left, head_right = st.columns([3, 1.15], gap="large")
    with head_left:
        st.markdown(
            '<div class="card-title">Tren sentimen & volume ulasan</div>'
            '<div class="card-sub">Area menunjukkan volume per sentimen; garis gelap menunjukkan negative rate.</div>',
            unsafe_allow_html=True,
        )
    with head_right:
        granularity = st.radio(
            "Granularitas",
            options=["Mingguan", "Harian"],
            horizontal=True,
            label_visibility="collapsed",
            key="trend_granularity",
        )
    trend_figure = build_trend_figure(filtered_reviews, granularity)
    st.plotly_chart(
        trend_figure,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        key="trend_chart",
    )

with st.container(border=True):
    head_left, head_right = st.columns([3, 1.15], gap="large")
    with head_left:
        st.markdown(
            '<div class="card-title">Breakdown sentimen per kategori</div>'
            '<div class="card-sub">Kategori diurutkan berdasarkan jumlah keluhan negatif terbanyak.</div>',
            unsafe_allow_html=True,
        )
    with head_right:
        category_mode = st.radio(
            "Tampilan",
            options=["Jumlah", "Persentase"],
            horizontal=True,
            label_visibility="collapsed",
            key="category_mode",
        )
    category_figure = build_category_figure(filtered_reviews, category_mode)
    st.plotly_chart(
        category_figure,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        key="category_chart",
    )

strict_negative = negative_frame[negative_frame["rating"] <= 2]
if len(strict_negative) < 3:
    strict_negative = negative_frame
negative_texts = tuple(strict_negative["clean_text"].fillna("").astype(str).tolist())
ngram_frame = cached_ngrams(negative_texts, top_n=12) if len(negative_texts) >= 3 else pd.DataFrame()
top_ngram_label = (
    str(ngram_frame.iloc[0]["ngram"]) if not ngram_frame.empty else "pola belum cukup data"
)

with st.container(border=True):
    st.markdown(
        '<div class="card-title">Root cause analysis</div>'
        '<div class="card-sub">Top bigram/trigram dari ulasan negatif dan distribusi kategori keluhan bisnis.</div>',
        unsafe_allow_html=True,
    )
    ngram_col, complaint_col = st.columns([1.18, 0.82], gap="large")
    with ngram_col:
        st.markdown(
            '<div class="mini-label">Topik yang paling sering dikeluhkan</div>',
            unsafe_allow_html=True,
        )
        if ngram_frame.empty:
            st.markdown(
                '<div class="empty-card" style="padding:2.1rem 1rem;"><h3 style="font-size:0.92rem;">Belum cukup data</h3>'
                '<p style="font-size:0.74rem;">Tambahkan lebih banyak ulasan negatif pada filter aktif.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.plotly_chart(
                build_ngram_figure(ngram_frame),
                width="stretch",
                theme=None,
                config=PLOT_CONFIG,
                key="ngram_chart",
            )
    with complaint_col:
        st.markdown(
            '<div class="mini-label">Distribusi kategori keluhan</div>',
            unsafe_allow_html=True,
        )
        if complaint_counts_all.empty:
            st.markdown(
                '<div class="empty-card" style="padding:2.1rem 1rem;"><h3 style="font-size:0.92rem;">Tidak ada keluhan</h3>'
                '<p style="font-size:0.74rem;">Semua ulasan pada filter ini positif atau netral.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.plotly_chart(
                build_complaint_figure(filtered_reviews),
                width="stretch",
                theme=None,
                config=PLOT_CONFIG,
                key="complaint_chart",
            )


# ---------------------------------------------------------------------------
# Section 3 — Automated business recommendations
# ---------------------------------------------------------------------------
section_header(
    "03",
    "Action center",
    "Insight otomatis dan rekomendasi prioritas berdasarkan akar masalah dominan.",
)

if metrics["negative_delta"] is None:
    trend_sentence = "Perbandingan 30 hari belum tersedia pada periode ini."
elif metrics["negative_delta"] > 0:
    trend_sentence = (
        f"Negative rate naik <b>{fmt_dec(metrics['negative_delta'], 1)} poin</b> dibanding 30 hari "
        "sebelumnya, sehingga butuh perhatian minggu ini."
    )
else:
    trend_sentence = (
        f"Negative rate turun <b>{fmt_dec(abs(metrics['negative_delta']), 1)} poin</b> dibanding "
        "30 hari sebelumnya. Pertahankan inisiatif yang sudah berjalan."
    )

top_action_title = (
    PLAYBOOK.get(top_complaint, PLAYBOOK["Lainnya"])["title"] if top_complaint else "Tidak ada aksi kritis"
)
brief_text = (
    f"Dari <b>{fmt_int(len(filtered_reviews))}</b> ulasan pada periode ini, "
    f"<b>{fmt_pct(negative_rate)}</b> terdeteksi negatif dengan rata-rata rating "
    f"<b>{fmt_dec(avg_rating, 2)}</b>. "
)
if top_complaint:
    brief_text += (
        f"<span class='hl'>{esc(top_complaint)}</span> menyumbang "
        f"<b>{fmt_pct(top_complaint_share)}</b> dari seluruh keluhan, dengan sinyal utama "
        f"<b>“{esc(top_ngram_label)}”</b>. {trend_sentence} "
        f"Rekomendasi prioritas: <b>{esc(top_action_title)}</b>."
    )
else:
    brief_text += "Tidak ada keluhan negatif yang terdeteksi pada filter aktif."

st.markdown(
    f"""
    <div class="brief">
        <div class="brief-label"><span class="pulse"></span> Automated executive brief</div>
        <h3>{esc(top_action_title) if top_complaint else 'Pelanggan relatif puas pada filter ini'}</h3>
        <p>{brief_text}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if top_complaint:
    top_signals = category_signals(filtered_reviews, top_complaint)
    st.markdown(
        build_primary_recommendation(
            top_complaint,
            top_complaint_count,
            top_complaint_share,
            negative_count_total,
            top_signals,
            top_ngram_label,
            is_top=True,
        ),
        unsafe_allow_html=True,
    )

    remaining_categories = [category for category in complaint_counts_all.index if category != top_complaint][:2]
    if remaining_categories:
        rec_columns = st.columns(len(remaining_categories), gap="medium")
        for column, category in zip(rec_columns, remaining_categories):
            category_count = int(complaint_counts_all[category])
            category_share = (
                category_count / negative_count_total * 100 if negative_count_total else 0.0
            )
            with column:
                st.markdown(
                    build_compact_recommendation(category, category_count, category_share),
                    unsafe_allow_html=True,
                )
else:
    st.markdown(
        """
        <div class="empty-card" style="text-align:left; padding:1.5rem 1.7rem;">
            <h3 style="font-size:0.98rem;">Tidak ada keluhan negatif pada filter aktif</h3>
            <p>Pertahankan kualitas layanan dan gunakan ulasan positif sebagai bahan kampanye social proof.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Section 4 — Live AI analyzer & data explorer
# ---------------------------------------------------------------------------
section_header(
    "04",
    "AI workbench",
    "Uji model secara real-time dan telusuri ulasan level individual.",
)

live_tab, explorer_tab = st.tabs(["Live IndoBERT Tester", "Data Explorer"])

# ----------------------------- Tab 1: live tester --------------------------
with live_tab:
    examples = {
        "Pengiriman telat": (
            "Pesanan sudah 11 hari belum sampai juga, resi cuma bilang dalam perjalanan. "
            "Admin juga tidak pernah membalas chat saya. Kecewa banget."
        ),
        "Produk rusak": (
            "Barang datang dalam kondisi dus penyok parah dan segel sudah lepas. "
            "Produk tergores karena cuma dilapisi plastik tipis."
        ),
        "Pujian": (
            "Packing rapi banget pakai bubble wrap tebal, barang original dan pengiriman "
            "cuma dua hari. Kualitas sesuai harga, recommended seller!"
        ),
        "Masalah CS": (
            "Minta refund malah diabaikan, admin cuek dan menyuruh menghubungi ekspedisi sendiri. "
            "Sudah chat tiga kali tetap tidak ada solusi."
        ),
    }

    input_col, result_col = st.columns([1.06, 0.94], gap="large")

    with input_col:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Live IndoBERT tester</div>'
                '<div class="card-sub">Tempel teks ulasan bebas, lalu jalankan analisis sentimen dan deteksi kategori keluhan.</div>',
                unsafe_allow_html=True,
            )
            selected_example = st.radio(
                "Contoh cepat",
                options=list(examples.keys()),
                index=None,
                horizontal=True,
                key="live_example",
                label_visibility="collapsed",
            )
            if selected_example and st.session_state.get("last_example") != selected_example:
                st.session_state["live_text"] = examples[selected_example]
                st.session_state["last_example"] = selected_example

            review_text = st.text_area(
                "Teks ulasan",
                key="live_text",
                height=155,
                placeholder=(
                    "Contoh: Barang sudah 10 hari belum sampai, admin tidak dibalas. "
                    "Packing juga penyok dan produk rusak."
                ),
            )

            analyze_col, clear_col = st.columns([1.55, 1], gap="small")
            with analyze_col:
                analyze_clicked = st.button(
                    "Analisis sentimen",
                    type="primary",
                    width="stretch",
                    key="analyze_live",
                )
            with clear_col:
                def reset_live() -> None:
                    st.session_state["live_text"] = ""
                    st.session_state["live_result"] = None
                    st.session_state["live_example"] = None
                    st.session_state["last_example"] = None

                st.button(
                    "Bersihkan",
                    width="stretch",
                    key="clear_live",
                    on_click=reset_live,
                )

            if analyze_clicked:
                text_to_analyze = (review_text or "").strip()
                if not text_to_analyze:
                    st.warning("Masukkan teks ulasan terlebih dahulu.")
                else:
                    with st.spinner("Menjalankan IndoRoBERTa..."):
                        engine = get_engine()
                        prediction = engine.predict_one(text_to_analyze)
                    complaint_category, keywords, complaint_score = detect_complaint_category(
                        text_to_analyze, prediction["sentiment"]
                    )
                    st.session_state["live_result"] = {
                        "text": text_to_analyze,
                        "sentiment": prediction["sentiment"],
                        "confidence": prediction["confidence_score"],
                        "probabilities": prediction["probabilities"],
                        "category": complaint_category,
                        "keywords": keywords,
                        "clean": clean_text(text_to_analyze),
                        "backend": engine.backend_label,
                    }

    with result_col:
        with st.container(border=True):
            result = st.session_state.get("live_result")
            if not result:
                st.markdown(
                    """
                    <div class="placeholder-panel">
                        <h4>Hasil analisis muncul di sini</h4>
                        <p>Model akan menampilkan sentimen, confidence score, probabilitas tiap kelas,
                        serta kategori keluhan yang terdeteksi secara otomatis.</p>
                    </div>
                    <div class="model-note">IndoRoBERTa · 3-class sentiment · cached after first load</div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                probabilities = result["probabilities"]
                keywords_html = "".join(
                    f'<span class="chip">{esc(keyword)}</span>'
                    for keyword in result["keywords"]
                )
                category_text = (
                    "Tidak ada indikasi keluhan"
                    if result["category"] == NO_COMPLAINT
                    else result["category"]
                )
                quote = result["text"]
                if len(quote) > 280:
                    quote = quote[:277] + "..."
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-top">
                            {sentiment_badge(result['sentiment'])}
                            <span class="confidence-pill">Confidence {fmt_pct(result['confidence'] * 100)}</span>
                        </div>
                        <div class="result-headline">{esc(sentiment_label(result['sentiment']))} sentiment terdeteksi</div>
                        <div class="result-quote">“{esc(quote)}”</div>
                        <div class="mini-label">Kategori keluhan</div>
                        <div class="result-category">{esc(category_text)}</div>
                        <div class="chip-row">{keywords_html or '<span class="chip">Tidak ada keyword keluhan</span>'}</div>
                        <div class="mini-label">Teks ternormalisasi</div>
                        <div class="normalized">{esc(result['clean'][:360])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                gauge_col, prob_col = st.columns([0.9, 1.1], gap="medium")
                with gauge_col:
                    st.plotly_chart(
                        build_gauge(result["confidence"], result["sentiment"]),
                        width="stretch",
                        theme=None,
                        config=PLOT_CONFIG,
                        key="live_gauge",
                    )
                with prob_col:
                    rows = []
                    for sentiment in ("positive", "neutral", "negative"):
                        value = float(probabilities.get(sentiment, 0.0))
                        rows.append(
                            f'<div class="prob-row">'
                            f'<span class="prob-label">{esc(sentiment_label(sentiment))}</span>'
                            f'<div class="prob-track"><div class="prob-fill" style="width:{value * 100:.1f}%;background:{SENTIMENT_COLORS[sentiment]};"></div></div>'
                            f'<span class="prob-value">{fmt_pct(value * 100)}</span>'
                            f'</div>'
                        )
                    st.markdown(
                        '<div class="mini-label" style="margin-top:0.4rem;">Distribusi probabilitas</div>'
                        '<div class="prob-list">'
                        + "".join(rows)
                        + "</div>"
                        + f'<div class="model-note">Model · {esc(result["backend"])}</div>',
                        unsafe_allow_html=True,
                    )

# ----------------------------- Tab 2: explorer ----------------------------
with explorer_tab:
    display = pd.DataFrame(
        {
            "Tanggal": filtered_reviews["review_date"].dt.strftime("%d/%m/%Y"),
            "Kategori": filtered_reviews["category"],
            "Produk": filtered_reviews["product_name"],
            "Rating": filtered_reviews["rating"].map(
                lambda value: (
                    "★" * int(value) + "☆" * (5 - int(value))
                    if pd.notna(value) and 1 <= int(value) <= 5
                    else "—"
                )
            ),
            "Sentimen": filtered_reviews["sentiment"].map(sentiment_label),
            "Confidence (%)": (filtered_reviews["confidence_score"].clip(0, 1) * 100).round(0).astype(int),
            "Kategori Keluhan": filtered_reviews["complaint_category"],
            "Ulasan": filtered_reviews["original_text"],
            "Sinyal": filtered_reviews["matched_keywords"].str.replace(", ", " · ", regex=False),
        }
    )

    sentiment_cell_styles = {
        "Positif": "background-color:#D1FAE5;color:#047857;font-weight:700;",
        "Netral": "background-color:#EEF2F7;color:#475569;font-weight:700;",
        "Negatif": "background-color:#FFE4E6;color:#BE123C;font-weight:700;",
    }
    complaint_soft_styles = {
        "Logistik & Pengiriman": "background-color:#FFF7ED;color:#C2410C;",
        "Kualitas Produk": "background-color:#FEF2F2;color:#B91C1C;",
        "Kemasan & Kerusakan": "background-color:#F5F3FF;color:#6D28D9;",
        "Layanan Pelanggan": "background-color:#F0F9FF;color:#0369A1;",
        "Harga & Promo": "background-color:#FFFBEB;color:#B45309;",
        "Lainnya": "background-color:#F8FAFC;color:#64748B;",
        "Tidak Ada": "color:#94A3B8;",
    }

    styled = display.style.map(
        lambda value: sentiment_cell_styles.get(value, ""), subset=["Sentimen"]
    ).map(
        lambda value: complaint_soft_styles.get(value, ""), subset=["Kategori Keluhan"]
    )

    export_frame = filtered_reviews[
        [
            "review_uid", "review_date", "category", "product_name", "rating",
            "original_text", "clean_text", "sentiment", "confidence_score",
            "p_positive", "p_neutral", "p_negative", "complaint_category",
            "matched_keywords", "source", "model_name",
        ]
    ].copy()
    export_frame["review_date"] = export_frame["review_date"].dt.strftime("%Y-%m-%d")
    export_csv = export_frame.to_csv(index=False).encode("utf-8-sig")

    explorer_head, export_col = st.columns([3.2, 0.9], gap="medium")
    with explorer_head:
        st.markdown(
            f"""
            <div class="explorer-head">
                <div>
                    <h3>Review-level explorer</h3>
                    <p>{fmt_int(len(filtered_reviews))} ulasan · badge warna untuk sentimen dan kategori keluhan.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with export_col:
        st.download_button(
            "Export CSV",
            data=export_csv,
            file_name="voc_filtered_reviews.csv",
            mime="text/csv",
            width="stretch",
            key="export_csv",
        )

    st.dataframe(
        styled,
        hide_index=True,
        height=540,
        width="stretch",
        column_config={
            "Tanggal": st.column_config.TextColumn(width="small"),
            "Kategori": st.column_config.TextColumn(width="small"),
            "Produk": st.column_config.TextColumn(width="medium"),
            "Rating": st.column_config.TextColumn(width="small"),
            "Sentimen": st.column_config.TextColumn(width="small"),
            "Confidence (%)": st.column_config.ProgressColumn(
                min_value=0,
                max_value=100,
                format="%d%%",
                width="small",
            ),
            "Kategori Keluhan": st.column_config.TextColumn(width="medium"),
            "Ulasan": st.column_config.TextColumn(width="large"),
            "Sinyal": st.column_config.TextColumn(width="medium"),
        },
    )

    st.caption(
        "Export CSV memuat skema lengkap termasuk probabilitas per kelas, teks bersih, "
        "kategori keluhan, dan metadata model."
    )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div style="margin-top:2rem; padding-top:1rem; border-top:1px solid #E5EAF3;
                display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;
                color:#94A3B8; font-size:0.68rem;">
        <span>VoC Command Center · Sentiment & Topic Intelligence</span>
        <span>IndoRoBERTa · TF-IDF bigram/trigram · SQLite · Streamlit</span>
    </div>
    """,
    unsafe_allow_html=True,
)
