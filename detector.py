from transformers import pipeline
import re

# Load model once at startup
print("[iFact] Loading fake news detection model...")

detector = pipeline(
    "text-classification",
    model="hamzab/roberta-fake-news-classification",
    truncation=True,
    max_length=512
)

print("[iFact] Model loaded successfully.")


def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s.,!?-]', '', text)
    return text.strip()


def detect_fake_news(text: str) -> dict:
    text = clean_text(text)

    if len(text) < 20:
        return {
            "result": "uncertain",
            "credibility_score": 50,
            "confidence": 0,
            "reason": "Text too short for analysis"
        }

    try:
        output = detector(text[:512])[0]
        label = output["label"].lower()
        confidence = round(output["score"] * 100, 2)

        # Map model labels to our system
        if "fake" in label or label == "label_0":
            result = "fake"
            credibility_score = round(100 - confidence, 2)
        else:
            result = "real"
            credibility_score = round(confidence, 2)

        return {
            "result": result,
            "credibility_score": credibility_score,
            "confidence": confidence,
            "reason": f"Model confidence: {confidence}%"
        }

    except Exception as e:
        return {
            "result": "uncertain",
            "credibility_score": 50,
            "confidence": 0,
            "reason": f"Detection error: {str(e)}"
        }