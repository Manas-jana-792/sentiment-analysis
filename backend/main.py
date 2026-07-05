# Import LIbraries
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# APP INIT

app = FastAPI(
    title="Sentiment Analysis API",
    description="IMDB Movie Review Sentiment Analyzer",
    version="1.0.0"
)


# LOAD MODEL

model = joblib.load("../models/sentiment_model.pkl")
tfidf = joblib.load("../models/tfidf_vectorizer.pkl")


# NLTK SETUP

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


# TEXT CLEANING

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens
              if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)


# REQUEST SCHEMA

class ReviewInput(BaseModel):
    review: str


# ENDPOINTS

@app.get("/")
def root():
    return {
        "message": "Sentiment Analysis API 🎬",
        "endpoints": ["/predict", "/docs"]
    }

@app.post("/predict")
def predict_sentiment(data: ReviewInput):
    try:
        # Clean
        cleaned = clean_text(data.review)

        # Predict
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized)[0]

        # Result
        sentiment = "Positive" if prediction == 1 else "Negative"
        confidence = round(float(max(probability)) * 100, 2)
        pos_prob = round(float(probability[1]) * 100, 2)
        neg_prob = round(float(probability[0]) * 100, 2)

        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "positive_probability": pos_prob,
            "negative_probability": neg_prob,
            "cleaned_review": cleaned
        }

    except Exception as e:
        return {"error": str(e)}