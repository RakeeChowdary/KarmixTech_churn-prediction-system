"""
Customer Churn Prediction System
NLP Module — Customer Review Sentiment Analysis
Uses NLTK + TextBlob for sentiment scoring
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")

try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except Exception:
    TEXTBLOB_AVAILABLE = False


class SentimentAnalyzer:
    """
    NLP-based sentiment analysis for customer reviews.
    Produces polarity scores, subjectivity, and keyword flags.
    """

    # Churn-signal keywords
    CHURN_KEYWORDS    = ["switch", "leave", "cancel", "disappointed", "terrible",
                         "poor", "worst", "expensive", "outage", "unresponsive"]
    LOYALTY_KEYWORDS  = ["excellent", "great", "happy", "satisfied", "recommend",
                         "reliable", "smooth", "good", "love", "amazing"]
    COMPLAINT_PHRASES = ["billing error", "frequent outage", "unresponsive",
                         "thinking of switching", "another provider"]

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer() if NLTK_AVAILABLE else None
        self.stop_words = set(stopwords.words("english")) if NLTK_AVAILABLE else set()

    # ──────────────────────────────────────
    def _clean_text(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _tokenize_and_lemmatize(self, text: str) -> list:
        if not NLTK_AVAILABLE:
            return text.split()
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 2]
        if self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens

    def _get_sentiment_scores(self, text: str) -> dict:
        """Return polarity and subjectivity via TextBlob, fallback to keyword heuristic."""
        if TEXTBLOB_AVAILABLE:
            blob = TextBlob(text)
            polarity     = blob.sentiment.polarity       # –1 to +1
            subjectivity = blob.sentiment.subjectivity   # 0 to 1
        else:
            # Keyword heuristic
            tokens = set(text.split())
            pos_hits = len(tokens & set(self.LOYALTY_KEYWORDS))
            neg_hits = len(tokens & set(self.CHURN_KEYWORDS))
            polarity     = (pos_hits - neg_hits) / max(pos_hits + neg_hits, 1)
            subjectivity = 0.5

        return {"polarity": round(polarity, 4), "subjectivity": round(subjectivity, 4)}

    def _keyword_flags(self, text: str) -> dict:
        lower = text.lower()
        churn_hit   = int(any(kw in lower for kw in self.CHURN_KEYWORDS))
        loyalty_hit = int(any(kw in lower for kw in self.LOYALTY_KEYWORDS))
        complaint   = int(any(ph in lower for ph in self.COMPLAINT_PHRASES))
        return {
            "churn_keyword_flag":   churn_hit,
            "loyalty_keyword_flag": loyalty_hit,
            "complaint_phrase_flag": complaint,
        }

    def analyze_single(self, text: str) -> dict:
        cleaned = self._clean_text(text)
        tokens  = self._tokenize_and_lemmatize(cleaned)
        scores  = self._get_sentiment_scores(cleaned)
        flags   = self._keyword_flags(cleaned)

        # Categorise polarity
        if scores["polarity"] > 0.1:
            label = "Positive"
        elif scores["polarity"] < -0.1:
            label = "Negative"
        else:
            label = "Neutral"

        return {
            "cleaned_text":   cleaned,
            "token_count":    len(tokens),
            "polarity":       scores["polarity"],
            "subjectivity":   scores["subjectivity"],
            "sentiment_label": label,
            **flags,
        }

    def analyze_dataframe(self, df: pd.DataFrame, text_col: str = "customer_review") -> pd.DataFrame:
        """Add NLP-derived columns to the dataframe."""
        if text_col not in df.columns:
            print(f"⚠️  Column '{text_col}' not found; skipping NLP.")
            return df

        print(f"🔤 Analyzing {len(df)} reviews with NLP...")
        results = df[text_col].apply(self.analyze_single)
        nlp_df  = pd.DataFrame(results.tolist())

        df["nlp_polarity"]         = nlp_df["polarity"]
        df["nlp_subjectivity"]     = nlp_df["subjectivity"]
        df["nlp_sentiment"]        = nlp_df["sentiment_label"]
        df["nlp_token_count"]      = nlp_df["token_count"]
        df["churn_keyword_flag"]   = nlp_df["churn_keyword_flag"]
        df["loyalty_keyword_flag"] = nlp_df["loyalty_keyword_flag"]
        df["complaint_phrase_flag"]= nlp_df["complaint_phrase_flag"]

        # Encode sentiment label numerically
        sentiment_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
        df["nlp_sentiment_score"]  = df["nlp_sentiment"].map(sentiment_map).fillna(0)

        print(f"✅ NLP analysis complete")
        print(f"   Positive: {(df['nlp_sentiment']=='Positive').sum()} | "
              f"Neutral: {(df['nlp_sentiment']=='Neutral').sum()} | "
              f"Negative: {(df['nlp_sentiment']=='Negative').sum()}")
        return df

    def get_nlp_features(self) -> list:
        return ["nlp_polarity", "nlp_subjectivity", "nlp_sentiment_score",
                "churn_keyword_flag", "loyalty_keyword_flag", "complaint_phrase_flag"]


if __name__ == "__main__":
    sample_reviews = [
        "Great service, very satisfied with the connection speed.",
        "Terrible experience, thinking of switching to another provider.",
        "Average service, nothing exceptional.",
        "Very disappointed with the constant billing errors.",
        "Reliable network, rarely face any connectivity issues.",
    ]
    analyzer = SentimentAnalyzer()
    for rev in sample_reviews:
        result = analyzer.analyze_single(rev)
        print(f"\n📝 Review: {rev[:60]}...")
        print(f"   Polarity: {result['polarity']} | Label: {result['sentiment_label']} | Churn flag: {result['churn_keyword_flag']}")