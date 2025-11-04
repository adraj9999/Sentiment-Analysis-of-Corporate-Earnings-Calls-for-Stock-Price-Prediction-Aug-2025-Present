# sentiment/vader_sentiment.py

from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Ensure lexicon is available (only needs to download once per machine)
nltk.download("vader_lexicon", quiet=True)

# Initialize analyzer globally so it's reused
analyzer = SentimentIntensityAnalyzer()

def get_vader_sentiment(text: str) -> dict:
    """
    Run VADER sentiment analysis on the given text.
    
    Returns:
        dict with 'neg', 'neu', 'pos', and 'compound' scores
    """
    if not isinstance(text, str) or text.strip() == "":
        return {"neg": 0.0, "neu": 0.0, "pos": 0.0, "compound": 0.0}

    scores = analyzer.polarity_scores(text)
    return scores