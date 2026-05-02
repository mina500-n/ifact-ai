from flask import Flask, request, jsonify
from flask_cors import CORS
from detector import detect_fake_news
from sentiment import analyze_sentiment

app = Flask(__name__)
CORS(app)  # Allow Laravel to call this API


@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "iFact AI API",
        "version": "1.0"
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()

    # Validate input
    if not data or "text" not in data:
        return jsonify({
            "error": "Missing 'text' field in request body"
        }), 400

    text = data["text"].strip()

    if len(text) < 20:
        return jsonify({
            "error": "Text must be at least 20 characters"
        }), 400

    # Run both analyses
    detection = detect_fake_news(text)
    sentiment = analyze_sentiment(text)

    # Combine results
    response = {
        "result":            detection["result"],
        "credibility_score": detection["credibility_score"],
        "confidence":        detection["confidence"],
        "sentiment":         sentiment["sentiment"],
        "sentiment_score":   sentiment["sentiment_score"],
        "reason":            detection["reason"],
        "word_count":        len(text.split()),
        "char_count":        len(text)
    }

    return jsonify(response)


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"message": "pong"})


if __name__ == "__main__":
    print("[iFact] Starting AI server on port 5000...")
    app.run(host="0.0.0.0", port=5000, debug=False)