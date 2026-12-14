"""SQLite access helpers for the VoC dashboard.

All reads return pandas DataFrames with predictable dtypes so the Streamlit
app can cache them safely.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.config import DB_PATH

_CANONICAL_COLUMNS = [
    "review_uid",
    "review_date",
    "category",
    "product_name",
    "rating",
    "original_text",
    "clean_text",
    "normalized_text",
    "sentiment",
    "confidence_score",
    "p_positive",
    "p_neutral",
    "p_negative",
    "complaint_category",
    "matched_keywords",
    "source",
    "model_name",
    "processed_at",
]


def connect(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with sensible defaults."""
    connection = sqlite3.connect(str(db_path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL;")
    return connection


def table_exists(db_path: str | Path, table: str = "processed_reviews") -> bool:
    path = Path(db_path)
    if not path.exists():
        return False
    with connect(path) as connection:
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
    return row is not None


def load_reviews(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Load processed reviews, newest first, with typed date/rating columns."""
    if not table_exists(db_path):
        return pd.DataFrame(columns=_CANONICAL_COLUMNS)

    with connect(db_path) as connection:
        frame = pd.read_sql_query(
            """
            SELECT
                review_uid,
                review_date,
                category,
                product_name,
                rating,
                original_text,
                clean_text,
                normalized_text,
                sentiment,
                confidence_score,
                p_positive,
                p_neutral,
                p_negative,
                complaint_category,
                matched_keywords,
                source,
                model_name,
                processed_at
            FROM processed_reviews
            ORDER BY date(review_date) DESC, id DESC
            """,
            connection,
        )

    if frame.empty:
        return frame

    frame["review_date"] = pd.to_datetime(frame["review_date"], errors="coerce")
    frame = frame.dropna(subset=["review_date"]).copy()
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
    for column in ("confidence_score", "p_positive", "p_neutral", "p_negative"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["sentiment"] = frame["sentiment"].fillna("neutral").astype(str)
    frame["category"] = frame["category"].fillna("Lainnya").astype(str)
    frame["complaint_category"] = frame["complaint_category"].fillna("Tidak Ada").astype(str)
    frame["product_name"] = frame["product_name"].fillna("").astype(str)
    frame["original_text"] = frame["original_text"].fillna("").astype(str)
    frame["clean_text"] = frame["clean_text"].fillna("").astype(str)
    frame["matched_keywords"] = frame["matched_keywords"].fillna("").astype(str)
    frame["source"] = frame["source"].fillna("unknown").astype(str)
    return frame.reset_index(drop=True)


def load_negative_ngrams(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Load the pre-computed n-gram table (used as a fast fallback)."""
    if not table_exists(db_path, "negative_ngrams"):
        return pd.DataFrame(columns=["ngram", "n_words", "frequency", "score", "rank"])
    with connect(db_path) as connection:
        frame = pd.read_sql_query(
            "SELECT ngram, n_words, frequency, score, rank FROM negative_ngrams ORDER BY rank",
            connection,
        )
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce").fillna(0.0)
    return frame


def load_pipeline_runs(db_path: str | Path = DB_PATH) -> pd.DataFrame:
    """Return pipeline execution metadata for the operations footer."""
    if not table_exists(db_path, "pipeline_runs"):
        return pd.DataFrame()
    with connect(db_path) as connection:
        frame = pd.read_sql_query(
            "SELECT * FROM pipeline_runs ORDER BY id DESC LIMIT 10", connection
        )
    return frame


def database_overview(db_path: str | Path = DB_PATH) -> dict:
    """Lightweight health information shown in the sidebar."""
    path = Path(db_path)
    if not table_exists(path):
        return {"exists": False, "rows": 0, "size_mb": 0.0, "last_run": None}
    with connect(path) as connection:
        rows = connection.execute("SELECT COUNT(*) FROM processed_reviews").fetchone()[0]
        last_run = None
        if table_exists(path, "pipeline_runs"):
            row = connection.execute(
                "SELECT run_at FROM pipeline_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            last_run = row[0] if row else None
    return {
        "exists": True,
        "rows": int(rows),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "last_run": last_run,
    }
