from transformers import pipeline

print("[iFact] Loading sentiment analysis model...")

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    truncation=True,
    max_length=512
)

print("[iFact] Sentiment model loaded.")


def analyze_sentiment(text: str) -> dict:
    try:
        output = sentiment_analyzer(text[:512])[0]
        label = output["label"].lower()
        score = round(output["score"] * 100, 2)

        # Normalize labels
        if "positive" in label or label == "pos":
            sentiment = "positive"
        elif "negative" in label or label == "neg":
            sentiment = "negative"
        else:
            sentiment = "neutral"

        return {
            "sentiment": sentiment,
            "sentiment_score": score
        }

    except Exception as e:
        return {
            "sentiment": "neutral",
            "sentiment_score": 50
        }