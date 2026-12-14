"""Central configuration for the Voice of Customer (VoC) project."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "voc_analytics.db"
SAMPLE_CSV_PATH = DATA_DIR / "sample_reviews.csv"

# ---------------------------------------------------------------------------
# NLP model
# ---------------------------------------------------------------------------
MODEL_NAME = "w11wo/indonesian-roberta-base-sentiment-classifier"
SENTIMENTS = ("positive", "neutral", "negative")
SENTIMENT_LABELS_ID = {
    "positive": "Positif",
    "neutral": "Netral",
    "negative": "Negatif",
}

# ---------------------------------------------------------------------------
# Business dimensions
# ---------------------------------------------------------------------------
PRODUCT_CATEGORIES = ("Elektronik", "Fashion", "Skincare", "Rumah Tangga")

COMPLAINT_CATEGORIES = (
    "Logistik & Pengiriman",
    "Kualitas Produk",
    "Kemasan & Kerusakan",
    "Layanan Pelanggan",
    "Harga & Promo",
    "Lainnya",
)

NO_COMPLAINT = "Tidak Ada"

COMPLAINT_COLORS = {
    "Logistik & Pengiriman": "#F97316",
    "Kualitas Produk": "#EF4444",
    "Kemasan & Kerusakan": "#8B5CF6",
    "Layanan Pelanggan": "#0EA5E9",
    "Harga & Promo": "#F59E0B",
    "Lainnya": "#94A3B8",
    "Tidak Ada": "#CBD5E1",
}

SENTIMENT_COLORS = {
    "positive": "#10B981",
    "neutral": "#94A3B8",
    "negative": "#F43F5E",
}

# Corporate palette shared by CSS and Plotly.
PALETTE = {
    "navy": "#0F172A",
    "navy_soft": "#1E293B",
    "slate": "#64748B",
    "slate_light": "#94A3B8",
    "surface": "#FFFFFF",
    "canvas": "#F4F6FB",
    "border": "#E5EAF3",
    "emerald": "#10B981",
    "emerald_soft": "#D1FAE5",
    "coral": "#F43F5E",
    "coral_soft": "#FFE4E6",
    "amber": "#F59E0B",
    "amber_soft": "#FEF3C7",
    "blue": "#3B82F6",
    "blue_soft": "#DBEAFE",
    "violet": "#8B5CF6",
}

# ---------------------------------------------------------------------------
# Pipeline defaults
# ---------------------------------------------------------------------------
DEFAULT_SYNTHETIC_COUNT = 360
RANDOM_SEED = 42
MODEL_MAX_LENGTH = 160
INFERENCE_BATCH_SIZE = 16
