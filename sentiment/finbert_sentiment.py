# sentiment/finbert_sentiment.py

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np

# Load the pretrained FinBERT model (first time it will download)
MODEL_NAME = "yiyanghkust/finbert-tone"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

def get_finbert_sentiment(text: str) -> dict:
    """
    Run FinBERT sentiment analysis on the given text.
    
    Returns:
        dict with 'positive', 'neutral', 'negative' probabilities
    """
    if not isinstance(text, str) or text.strip() == "":
        return {"positive": 0.0, "neutral": 0.0, "negative": 0.0}

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    probs = probs.detach().cpu().numpy()[0]

    return {
        "positive": float(probs[0]),
        "neutral": float(probs[1]),
        "negative": float(probs[2])
    }