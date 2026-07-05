# 🎬 Movie Review Sentiment Analyzer

A complete end-to-end **NLP project** that classifies movie reviews as **Positive** or **Negative** using Machine Learning. Built with a production-style **FastAPI backend** and an interactive **Streamlit frontend**.

---

## 🚀 Live Demo

- Frontend: _Coming soon..._
- API Docs: _Coming soon..._

---

## 📐 Architecture

```
Streamlit (Frontend)  →  FastAPI (Backend API)  →  ML Model  →  JSON Response
```

---

## 🧠 Model Performance

| Model | Accuracy | F1 Score | ROC AUC |
|---|---|---|---|
| **Logistic Regression** ✅ | **89%** | **0.89** | **0.96** |
| Naive Bayes | 86% | 0.86 | 0.93 |
| Random Forest | 85% | 0.85 | 0.93 |

> Best Model: **Logistic Regression** with TF-IDF (10k features, bigrams)

---

## ⚙️ Tech Stack

- **Backend:** FastAPI, Pydantic, Uvicorn
- **Frontend:** Streamlit
- **NLP:** NLTK, TF-IDF, Hugging Face Transformers (DistilBERT)
- **ML:** Scikit-learn, Logistic Regression
- **Tools:** Git, GitHub, Jupyter Notebook, VS Code

---

## ✨ Features

- Real-time sentiment prediction (Positive / Negative)
- Confidence score display
- Probability breakdown (Positive % vs Negative %)
- Quick example buttons for testing
- FastAPI REST backend with Swagger UI
- Clean dark-themed Streamlit UI
- Complete NLP preprocessing pipeline

---

## 📂 Project Structure

```
sentiment-analysis/
│
├── backend/
│   ├── main.py                # FastAPI app with /predict endpoint
│   └── requirements.txt
│
├── frontend/
│   ├── app.py                 # Streamlit UI
│   └── requirements.txt
│
├── models/
│   ├── sentiment_model.pkl    # Trained Logistic Regression
│   └── tfidf_vectorizer.pkl   # TF-IDF Vectorizer
│
├── notebooks/
│   └── sentiment_analysis.ipynb  # Training notebook
│
├── datasets/                  # Not included in repo (see Dataset section below)
│
└── README.md
```

> 📌 Note: The `datasets/` folder is **not pushed to GitHub** (files exceed GitHub's 100MB limit). See the [Dataset](#-dataset) section below to download it.

---

## 📊 Dataset

This project uses the **IMDB Dataset of 50K Movie Reviews**.

Download it from Kaggle:
[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

After downloading, place the CSV file(s) inside the `datasets/` folder before running the training notebook.

```
sentiment-analysis/
└── datasets/
    ├── IMDB Dataset.csv
    └── IMDB_cleaned.csv
```

> The trained model (`.pkl` files) is already included in `models/`, so you do **not** need the dataset just to run the app — it's only required if you want to retrain the model.

---

## 🔬 NLP Pipeline

```
Raw Review Text
      ↓
Lowercase conversion
      ↓
HTML tag removal (<br>, etc.)
      ↓
URL removal
      ↓
Special character removal
      ↓
Tokenization (NLTK)
      ↓
Stopword removal
      ↓
Lemmatization (WordNetLemmatizer)
      ↓
TF-IDF Vectorization (10k features, bigrams)
      ↓
Logistic Regression Prediction
      ↓
Sentiment + Confidence Score
```

---

## 🛠️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/Manas-jana-792/sentiment-analysis.git
cd sentiment-analysis
```

### 2. Start the FastAPI backend
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```
Backend runs at `http://127.0.0.1:8000`
Swagger docs at `http://127.0.0.1:8000/docs`

### 3. Start the Streamlit frontend (new terminal)
```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```
Frontend runs at `http://localhost:8501`

> ⚠️ Start backend first, then frontend!

---

## 📊 Example API Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
-H "Content-Type: application/json" \
-d '{"review": "This movie was absolutely amazing! Loved every moment."}'
```

**Response:**
```json
{
  "sentiment": "Positive",
  "confidence": 98.5,
  "positive_probability": 98.5,
  "negative_probability": 1.5,
  "cleaned_review": "movie absolutely amazing loved every moment"
}
```

---

## 📈 Model Comparison — Traditional ML vs BERT

| Approach | Model | Accuracy |
|---|---|---|
| Traditional ML | TF-IDF + Logistic Regression | **89%** |
| Transformer | DistilBERT (zero-shot) | ~80%* |

> *Zero-shot BERT without fine-tuning on domain-specific data. Fine-tuned BERT would achieve ~93-95%.

---

## ⚠️ Disclaimer

This project is built for **educational and portfolio purposes only**.

---

## 👤 Author

**Manas Jana**

B.Tech CSE (AI & ML) — Brainware University

[GitHub](https://github.com/Manas-jana-792) • [LinkedIn](https://linkedin.com/in/manas-jana-560a6829b)