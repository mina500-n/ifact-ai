# iFact AI Service — Python Flask API

The AI microservice for the iFact fake news detection platform.

## Endpoints

| Method | Endpoint   | Description              |
|--------|------------|--------------------------|
| GET    | /          | Health check             |
| GET    | /ping      | Ping the service         |
| POST   | /analyze   | Analyze text for fake news and sentiment |

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

## Example Request

```json
POST /analyze
{
  "text": "Your news article text here..."
}
```

## Example Response

```json
{
  "result": "fake",
  "credibility_score": 12.5,
  "confidence": 87.5,
  "sentiment": "negative",
  "sentiment_score": 91.2,
  "reason": "Model confidence: 87.5%",
  "word_count": 24,
  "char_count": 156
}
```

## Models Used

- `hamzab/roberta-fake-news-classification`
- `cardiffnlp/twitter-roberta-base-sentiment-latest`