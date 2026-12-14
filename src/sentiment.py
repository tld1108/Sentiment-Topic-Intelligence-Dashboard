"""Indonesian sentiment inference engine.

Primary backend: ``w11wo/indonesian-roberta-base-sentiment-classifier``
(IndoRoBERTa fine-tuned for 3-class sentiment). A transparent lexicon
fallback keeps the dashboard usable in offline / restricted environments,
and the active backend is reported in the UI and pipeline metadata.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Callable, Sequence

# Hugging Face uses symlinks on Windows which require Developer Mode. Disable
# them before importing huggingface_hub so local runs work out of the box.
if os.name == "nt":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:  # keep CLI output clean on first model download
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()
except Exception:  # pragma: no cover - defensive for future versions
    pass

from src.config import MODEL_MAX_LENGTH, MODEL_NAME
from src.text_processing import normalize_slang

logger = logging.getLogger(__name__)

_LABEL_ALIASES = {
    "positive": "positive",
    "positif": "positive",
    "negatif": "negative",
    "negative": "negative",
    "neutral": "neutral",
    "netral": "neutral",
}

_DEFAULT_LABELS = {0: "negative", 1: "neutral", 2: "positive"}

_POSITIVE_WORDS = {
    "bagus", "baik", "keren", "mantap", "puas", "suka", "senang", "cepat",
    "rapi", "aman", "sesuai", "original", "berkualitas", "murah", "layak",
    "rekomendasi", "nyaman", "wangi", "lembut", "awet", "kuat", "tebal",
    "lengkap", "ramah", "responsif", "terpercaya", "sempurna", "top",
    "memuaskan", "cocok", "berhasil", "untung", "terima kasih", "mantul",
    "oke", "ok", "bagusan", "kece", "cantik", "rapih", "tepat",
}
_NEGATIVE_WORDS = {
    "rusak", "cacat", "jelek", "buruk", "kecewa", "parah", "lambat",
    "terlambat", "lama", "mahal", "palsu", "tiruan", "bocor", "penyok",
    "pecah", "retak", "mati", "error", "gagal", "tipis", "murahan",
    "bermasalah", "mengecewakan", "marah", "kesal", "sedih", "sayang",
    "ribet", "susah", "cuek", "kasar", "bau", "iritasi", "gatal", "perih",
    "jerawat", "alergi", "kedaluwarsa", "basi", "hilang", "tipu", "bohong",
    "tidak sesuai", "tidak berfungsi", "tidak ramah", "tidak dibalas",
    "tidak sampai", "berbelit", "kapok", "nyesel", "menyesal", "buruk",
}
_NEGATIONS = {"tidak", "bukan", "belum", "jangan", "tanpa", "kurang"}
_INTENSIFIERS = {"sangat", "banget", "parah", "sekali", "amat", "terlalu", "paling"}


def _softmax(values: torch.Tensor) -> torch.Tensor:
    return torch.softmax(values, dim=-1)


class SentimentEngine:
    """Loads the transformer once and exposes batched sentiment inference."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.device = "cpu"
        self.backend = "transformer"
        self.load_error: str | None = None
        self.tokenizer = None
        self.model = None
        self.labels: dict[int, str] = dict(_DEFAULT_LABELS)
        self._load()

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------
    def _select_device(self) -> str:
        if self.requested_device:
            return self.requested_device
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load(self) -> None:
        try:
            logger.info("Loading sentiment model: %s", self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.device = self._select_device()
            self.model.to(self.device)
            self.model.eval()

            config_labels = getattr(self.model.config, "id2label", None) or {}
            mapped: dict[int, str] = {}
            for index, raw_label in config_labels.items():
                key = str(raw_label).strip().lower()
                if key in _LABEL_ALIASES:
                    mapped[int(index)] = _LABEL_ALIASES[key]
            if len(mapped) == 3 and set(mapped.values()) == {"positive", "neutral", "negative"}:
                self.labels = mapped
            else:
                self.labels = dict(_DEFAULT_LABELS)

            self.backend = "transformer"
            logger.info("Model ready on %s (labels=%s)", self.device.upper(), self.labels)
        except Exception as exc:  # pragma: no cover - depends on environment
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.backend = "lexicon"
            self.model = None
            self.tokenizer = None
            logger.warning(
                "Transformer unavailable, using lexicon fallback. Reason: %s", self.load_error
            )

    @property
    def is_transformer(self) -> bool:
        return self.backend == "transformer" and self.model is not None

    @property
    def backend_label(self) -> str:
        return "IndoRoBERTa" if self.is_transformer else "Lexicon fallback"

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict_batch(
        self,
        texts: Sequence[object],
        batch_size: int = 16,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[dict]:
        """Predict sentiment for a sequence of raw review strings."""
        raw_texts = [str(text) if text is not None else "" for text in texts]
        if not self.is_transformer:
            return [self._predict_lexicon(text) for text in raw_texts]

        results: list[dict] = []
        total = len(raw_texts)
        for start in range(0, total, batch_size):
            batch = raw_texts[start : start + batch_size]
            # Empty strings are handled deterministically and cheaply.
            empty_mask = [not text.strip() for text in batch]
            if all(empty_mask):
                results.extend(self._neutral_result() for _ in batch)
                continue

            encoded = self.tokenizer(
                [text if text.strip() else "tidak ada teks" for text in batch],
                padding=True,
                truncation=True,
                max_length=MODEL_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = self.model(**encoded).logits
                probabilities = _softmax(logits.float()).cpu()

            for index, probability in enumerate(probabilities):
                if empty_mask[index]:
                    results.append(self._neutral_result())
                    continue
                results.append(self._format_prediction(probability))

            if progress_callback is not None:
                progress_callback(min(start + batch_size, total), total)

        return results

    def predict_one(self, text: str) -> dict:
        return self.predict_batch([text], batch_size=1)[0]

    def _format_prediction(self, probability: torch.Tensor) -> dict:
        probability = probability.flatten()
        probs = {
            self.labels.get(index, "neutral"): float(probability[index].item())
            for index in range(len(probability))
        }
        # Guard against unexpected extra labels.
        for label in ("positive", "neutral", "negative"):
            probs.setdefault(label, 0.0)
        total = sum(probs.values()) or 1.0
        probs = {label: value / total for label, value in probs.items()}
        best_label = max(probs, key=probs.get)
        return {
            "sentiment": best_label,
            "confidence_score": round(probs[best_label], 4),
            "probabilities": {key: round(value, 4) for key, value in probs.items()},
        }

    @staticmethod
    def _neutral_result() -> dict:
        return {
            "sentiment": "neutral",
            "confidence_score": 0.34,
            "probabilities": {"positive": 0.33, "neutral": 0.34, "negative": 0.33},
        }

    def _predict_lexicon(self, text: str) -> dict:
        normalised = normalize_slang(text)
        tokens = re.findall(r"[a-z]+", normalised)
        positive_hits = 0.0
        negative_hits = 0.0

        for index, token in enumerate(tokens):
            weight = 1.0
            if index > 0 and tokens[index - 1] in _INTENSIFIERS:
                weight += 0.5
            negated = any(
                tokens[j] in _NEGATIONS
                for j in range(max(0, index - 2), index)
            )
            if token in _NEGATIVE_WORDS:
                if negated:
                    positive_hits += weight * 0.7
                else:
                    negative_hits += weight
            elif token in _POSITIVE_WORDS:
                if negated:
                    negative_hits += weight
                else:
                    positive_hits += weight

        raw = {
            "positive": 0.8 + positive_hits * 1.4,
            "neutral": 1.1,
            "negative": 0.8 + negative_hits * 1.4,
        }
        total = sum(raw.values())
        probs = {label: value / total for label, value in raw.items()}
        best_label = max(probs, key=probs.get)
        confidence = min(0.9, max(0.45, probs[best_label]))
        # Keep the reported confidence aligned with the displayed distribution.
        probs = {key: round(value, 4) for key, value in probs.items()}
        return {
            "sentiment": best_label,
            "confidence_score": round(probs[best_label], 4),
            "probabilities": probs,
        }
