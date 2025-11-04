"""
sentiment_analysis.py

Sentiment analysis utilities for earnings call transcripts.
- VADER (rule-based, fast)
- FinBERT (finance-specific transformer, optional, slower)

Features:
- Sentence-level scoring and aggregation
- FinBERT GPU/CPU auto-detection and graceful fallback
- Top positive/negative sentence extraction
- CLI usage to analyze a .txt file

Install (recommended):
  pip install nltk transformers torch

NLTK data (auto-downloaded if missing):
  punkt, vader_lexicon, stopwords

Model:
  FinBERT: https://huggingface.co/yiyanghkust/finbert-tone
"""

from __future__ import annotations

import json
import re
import sys
import argparse
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple

# NLTK
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize

# Optional transformers/torch
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
    _TRANSFORMERS_AVAILABLE = True
except Exception:
    _TRANSFORMERS_AVAILABLE = False

# -------------------------
# NLTK setup
# -------------------------
def _ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

_ensure_nltk()
_VADER = SentimentIntensityAnalyzer()

# -------------------------
# Text helpers
# -------------------------
def normalize_whitespace(text: str) -> str:
    """Light clean: keep punctuation/casing (important for VADER/FinBERT)."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()

def to_sentences(text: str) -> List[str]:
    """Split into sentences. Filters very short fragments."""
    try:
        sents = sent_tokenize(text)
    except Exception:
        sents = text.split(". ")
    sents = [s.strip() for s in sents if len(s.strip()) > 5]
    return sents

# -------------------------
# VADER scoring
# -------------------------
def vader_sentence_scores(sents: List[str]) -> List[float]:
    """Return VADER compound score per sentence."""
    if not sents:
        return []
    return [_VADER.polarity_scores(s)["compound"] for s in sents]

def vader_aggregate(compounds: List[float]) -> Dict[str, float]:
    """Aggregate VADER sentence compounds into features."""
    import numpy as np
    if not compounds:
        return {
            "vader_compound_mean": 0.0,
            "pos_sent_ratio": 0.0,
            "neg_sent_ratio": 0.0
        }
    arr = np.array(compounds, dtype=float)
    pos_ratio = float((arr > 0.05).mean())
    neg_ratio = float((arr < -0.05).mean())
    return {
        "vader_compound_mean": float(arr.mean()),
        "pos_sent_ratio": pos_ratio,
        "neg_sent_ratio": neg_ratio
    }

# -------------------------
# FinBERT scoring
# -------------------------
_FINBERT_PIPELINE: Optional[TextClassificationPipeline] = None

def get_finbert_pipeline() -> Optional[TextClassificationPipeline]:
    """Lazy-load FinBERT pipeline (GPU if available). Returns None if unavailable."""
    global _FINBERT_PIPELINE
    if _FINBERT_PIPELINE is not None:
        return _FINBERT_PIPELINE
    if not _TRANSFORMERS_AVAILABLE:
        return None
    try:
        model_name = "yiyanghkust/finbert-tone"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        device = 0 if torch.cuda.is_available() else -1
        _FINBERT_PIPELINE = TextClassificationPipeline(
            model=model,
            tokenizer=tokenizer,
            framework="pt",
            device=device,
            return_all_scores=True
        )
        return _FINBERT_PIPELINE
    except Exception:
        return None

def finbert_sentence_polarities(
    sents: List[str],
    max_sents: int = 200,
    batch_size: int = 16
) -> List[float]:
    """
    Return FinBERT polarity per sentence: polarity = P(positive) - P(negative).
    If FinBERT is unavailable, returns zeros.
    """
    pipe = get_finbert_pipeline()
    if not sents:
        return []
    sents = sents[:max_sents]
    if pipe is None:
        return [0.0] * len(sents)

    preds = []
    for i in range(0, len(sents), batch_size):
        batch = sents[i:i + batch_size]
        out = pipe(batch, truncation=True, max_length=256)
        preds.extend(out)

    polarities = []
    for item in preds:
        d = {x["label"].lower(): x["score"] for x in item}
        p = d.get("positive", 0.0)
        n = d.get("negative", 0.0)
        polarities.append(float(p - n))
    return polarities

def finbert_aggregate(polarities: List[float]) -> Dict[str, float]:
    """Aggregate FinBERT sentence polarities into features including class probabilities."""
    import numpy as np
    if not polarities:
        return {"fin_polarity": 0.0, "fin_pos": 0.0, "fin_neg": 0.0, "fin_neu": 1.0}
    arr = np.array(polarities, dtype=float)
    # Polarity mean
    polarity_mean = float(arr.mean())
    # Approximate class probs by thresholding (if full probs not available sentence-wise)
    pos = float((arr > 0.05).mean())
    neg = float((arr < -0.05).mean())
    neu = max(0.0, 1.0 - pos - neg)
    return {"fin_polarity": polarity_mean, "fin_pos": pos, "fin_neg": neg, "fin_neu": neu}

# -------------------------
# Results dataclasses
# -------------------------
@dataclass
class SentenceScore:
    sentence: str
    vader_compound: float
    fin_polarity: float

@dataclass
class SentimentResult:
    # Meta
    n_chars: int
    n_sentences: int

    # VADER aggregates
    vader_compound_mean: float
    pos_sent_ratio: float
    neg_sent_ratio: float

    # FinBERT aggregates
    fin_polarity: float
    fin_pos: float
    fin_neg: float
    fin_neu: float
    finbert_available: bool

    # Top sentences (by primary polarity metric: FinBERT if available else VADER)
    top_positive: List[SentenceScore]
    top_negative: List[SentenceScore]

    # Optional per-sentence details
    sentences: Optional[List[SentenceScore]] = None

# -------------------------
# Core API
# -------------------------
def analyze_transcript(
    text: str,
    use_finbert: bool = True,
    max_sents: int = 200,
    batch_size: int = 16,
    return_sentence_scores: bool = True,
    top_k: int = 3
) -> SentimentResult:
    """
    Analyze transcript sentiment using VADER and optionally FinBERT.

    Args:
      text: Raw transcript string.
      use_finbert: Whether to use FinBERT (requires transformers+torch).
      max_sents: Max sentences to process with FinBERT (speed/quality trade-off).
      batch_size: FinBERT batch size.
      return_sentence_scores: Include per-sentence scores in result.
      top_k: Number of top positive/negative sentences to return.

    Returns:
      SentimentResult with aggregates and optional sentence-level scores.
    """
    txt = normalize_whitespace(text or "")
    sents = to_sentences(txt)
    n_chars = len(txt)
    n_sents = len(sents)

    # VADER
    v_compounds = vader_sentence_scores(sents)
    v_agg = vader_aggregate(v_compounds)

    # FinBERT
    finbert_ok = bool(get_finbert_pipeline()) if (use_finbert and _TRANSFORMERS_AVAILABLE) else False
    f_pols = finbert_sentence_polarities(sents, max_sents=max_sents, batch_size=batch_size) if finbert_ok else [0.0] * min(n_sents, max_sents)
    f_agg = finbert_aggregate(f_pols)

    # Align per-sentence arrays (some may be truncated by max_sents)
    effective_len = min(n_sents, max_sents) if finbert_ok else n_sents
    sents_eff = sents[:effective_len]
    v_eff = v_compounds[:effective_len]
    f_eff = f_pols[:effective_len] if f_pols else [0.0] * effective_len

    # Choose primary polarity metric for ranking sentences
    primary = f_eff if finbert_ok else v_eff

    # Top positive/negative sentences
    pairs = list(zip(primary, sents_eff, v_eff, f_eff))
    pos_top_raw = sorted(pairs, key=lambda x: x[0], reverse=True)[:top_k]
    neg_top_raw = sorted(pairs, key=lambda x: x[0])[:top_k]

    top_positive = [SentenceScore(sentence=s, vader_compound=vc, fin_polarity=fp) for _, s, vc, fp in pos_top_raw]
    top_negative = [SentenceScore(sentence=s, vader_compound=vc, fin_polarity=fp) for _, s, vc, fp in neg_top_raw]

    sentences_detail = None
    if return_sentence_scores:
        sentences_detail = [
            SentenceScore(sentence=s, vader_compound=vc, fin_polarity=fp)
            for s, vc, fp in zip(sents_eff, v_eff, f_eff)
        ]

    return SentimentResult(
        n_chars=n_chars,
        n_sentences=n_sents,
        vader_compound_mean=v_agg["vader_compound_mean"],
        pos_sent_ratio=v_agg["pos_sent_ratio"],
        neg_sent_ratio=v_agg["neg_sent_ratio"],
        fin_polarity=f_agg["fin_polarity"],
        fin_pos=f_agg["fin_pos"],
        fin_neg=f_agg["fin_neg"],
        fin_neu=f_agg["fin_neu"],
        finbert_available=finbert_ok,
        top_positive=top_positive,
        top_negative=top_negative,
        sentences=sentences_detail
    )

# -------------------------
# CLI usage
# -------------------------
def _cli():
    parser = argparse.ArgumentParser(description="Analyze sentiment of an earnings call transcript.")
    parser.add_argument("--file", "-f", type=str, help="Path to transcript .txt file")
    parser.add_argument("--text", "-t", type=str, help="Raw transcript text (overrides --file)")
    parser.add_argument("--no-finbert", action="store_true", help="Disable FinBERT scoring")
    parser.add_argument("--max-sents", type=int, default=200, help="Max sentences for FinBERT")
    parser.add_argument("--batch-size", type=int, default=16, help="FinBERT batch size")
    parser.add_argument("--top-k", type=int, default=3, help="Top positive/negative sentences to return")
    parser.add_argument("--json-out", type=str, default="", help="Path to save JSON result")
    args = parser.parse_args()

    if not args.text and not args.file:
        print("Error: Provide --text or --file", file=sys.stderr)
        sys.exit(1)

    if args.text:
        content = args.text
    else:
        with open(args.file, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

    result = analyze_transcript(
        content,
        use_finbert=not args.no_finbert,
        max_sents=args.max_sents,
        batch_size=args.batch_size,
        return_sentence_scores=True,
        top_k=args.top_k
    )

    out = asdict(result)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON to {args.json_out}")
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    _cli()