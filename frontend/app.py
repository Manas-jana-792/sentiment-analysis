import streamlit as st
import requests


# PAGE CONFIG

st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)


# CUSTOM CSS

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #0E1117 0%, #131722 100%);
}

h1, h2, h3 {
    color: #F1F5F9;
    font-family: 'Segoe UI', sans-serif;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #2563EB, #1D4ED8);
    color: white;
    border-radius: 10px;
    border: none;
    height: 3em;
    font-size: 16px;
    font-weight: 600;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1D4ED8, #1E40AF);
    transform: translateY(-1px);
}

.positive-box {
    background: linear-gradient(135deg, #064E3B, #065F46);
    border: 1px solid #10B981;
    border-radius: 14px;
    padding: 24px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    color: white;
    margin: 10px 0;
}

.negative-box {
    background: linear-gradient(135deg, #7F1D1D, #991B1B);
    border: 1px solid #EF4444;
    border-radius: 14px;
    padding: 24px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    color: white;
    margin: 10px 0;
}

.stat-card {
    background: #161B22;
    border: 1px solid #1F2937;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    color: #F1F5F9;
}
</style>
""", unsafe_allow_html=True)
 
# API URL
 
API_URL = "http://127.0.0.1:8000"

 
# HEADER
 
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Paste any movie review below and instantly find out if it's **Positive** or **Negative**!")
st.markdown("---")
 
# INPUT
 
review = st.text_area(
    "📝 Enter Movie Review",
    placeholder="e.g. This movie was absolutely amazing! The storyline was gripping...",
    height=180
)

# Example buttons
st.markdown("**Quick Examples:**")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("😊 Positive Example"):
        st.session_state['example'] = "This movie was absolutely fantastic! The acting was superb and the storyline kept me engaged throughout. Highly recommended!"

with col2:
    if st.button("😢 Negative Example"):
        st.session_state['example'] = "Terrible film. Complete waste of time and money. The plot was nonsensical and the acting was awful. Avoid at all costs!"

with col3:
    if st.button("😐 Mixed Example"):
        st.session_state['example'] = "The movie had some good moments but overall it was quite disappointing. The first half was decent but second half was boring."

# Auto fill example
if 'example' in st.session_state:
    review = st.session_state['example']
    del st.session_state['example']
    st.rerun()

st.markdown("---")

 
# PREDICT BUTTON
 
predict_btn = st.button("🔍 Analyze Sentiment")

if predict_btn:
    if not review.strip():
        st.warning("⚠️ Please enter a movie review first!")
    else:
        with st.spinner("Analyzing review..."):
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json={"review": review},
                    timeout=10
                )
                response.raise_for_status()
                result = response.json()

                st.markdown("---")

                # Result Box
                if result['sentiment'] == "Positive":
                    st.markdown(f"""
                    <div class="positive-box">
                    😊 Positive Review<br><br>
                    <span style="font-size:36px;">{result['confidence']}%</span>
                    <br><small>Confidence Score</small>
                    </div>
                    """, unsafe_allow_html=True)
                    st.success("✅ This review has a POSITIVE sentiment!")
                else:
                    st.markdown(f"""
                    <div class="negative-box">
                    😢 Negative Review<br><br>
                    <span style="font-size:36px;">{result['confidence']}%</span>
                    <br><small>Confidence Score</small>
                    </div>
                    """, unsafe_allow_html=True)
                    st.error("❌ This review has a NEGATIVE sentiment!")

                # Probability Breakdown
                st.markdown("---")
                st.subheader("📊 Probability Breakdown")

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"""
                    <div class="stat-card">
                    😊 Positive<br>
                    <h2 style="color:#10B981">{result['positive_probability']}%</h2>
                    </div>
                    """, unsafe_allow_html=True)

                with col2:
                    st.markdown(f"""
                    <div class="stat-card">
                    😢 Negative<br>
                    <h2 style="color:#EF4444">{result['negative_probability']}%</h2>
                    </div>
                    """, unsafe_allow_html=True)

                # Progress bar
                st.markdown("**Sentiment Score:**")
                st.progress(result['positive_probability'] / 100)

            except requests.exceptions.ConnectionError:
                st.error("⚠️ Backend not running! Start FastAPI first: `uvicorn main:app --reload`")
            except Exception as e:
                st.error(f"Error: {e}")

 
# FOOTER
 
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#555;">
🎬 Movie Review Sentiment Analyzer<br>
<small>Powered by TF-IDF + Logistic Regression + FastAPI + Streamlit</small>
</div>
""", unsafe_allow_html=True)

# Model Info
with st.expander("📊 Model Information"):
    st.markdown("""
| Detail | Info |
|---|---|
| **Dataset** | IMDB 50,000 Movie Reviews |
| **Model** | Logistic Regression |
| **Vectorizer** | TF-IDF (10k features, bigrams) |
| **Accuracy** | 89% |
| **F1 Score** | 0.89 |
| **Backend** | FastAPI |
| **Frontend** | Streamlit |
""")