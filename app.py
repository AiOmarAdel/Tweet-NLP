
import re
import html
import numpy as np
import pandas as pd
import joblib as Jb
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer,WordNetLemmatizer
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# 1. PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Tweet NLP | Sentiment Analysis",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded"
)

MAX_LEN = 50

MODEL_PATH = "Tweet_sentiment_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"
ENCODER_PATH = "label_encoder.pkl"


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: #f5f5f5;
}

section[data-testid="stSidebar"] {
    background-color: #161b22;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #38bdf8;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 17px;
    margin-bottom: 30px;
}

.metric-card {
    background: #1e293b;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
    text-align: center;
}

.prediction {
    font-size: 30px;
    font-weight: bold;
    text-align: center;
}

.stButton button {
    width: 100%;
    border-radius: 10px;
    background-color: #0284c7;
    color: white;
    font-weight: bold;
    border: none;
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL AND ARTIFACTS
# ==========================================

@st.cache_resource
def load_artifacts():

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = Jb.load(file)

    with open(ENCODER_PATH, "rb") as file:
        label_encoder = Jb.load(file)

    return model, tokenizer, label_encoder


# ==========================================
# 4. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = str(text)

    # 1. Lowercase
    text = text.lower()

    # 2. Decode HTML entities
    text = html.unescape(text)

    # 3. Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # 4. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # 5. Remove mentions
    text = re.sub(r'@\w+', ' ', text)

    # 6. Keep hashtag words
    text = re.sub(r'#(\w+)', r'\1', text)

    # 7. Normalize repeated characters
    # coooool -> coool
    text = re.sub(r'(.)\1{3,}', r'\1\1\1', text)

    # 8. Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def predict_sentiment(text, model, tokenizer, label_encoder):

    cleaned_text = clean_text(text)

    sequence = tokenizer.texts_to_sequences([cleaned_text])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    predictions = model.predict(padded, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))

    predicted_label = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(predictions[predicted_index]) * 100

    probabilities = {
        label: float(prob) * 100
        for label, prob in zip(
            label_encoder.classes_,
            predictions
        )
    }

    return predicted_label, confidence, probabilities


# ==========================================
# 6. LOAD RESOURCES
# ==========================================

try:
    model, tokenizer, label_encoder = load_artifacts()

except Exception as error:

    st.error(
        "Could not load the model or its artifacts. "
        "Check your file paths and saved formats."
    )

    st.code(str(error))
    st.stop()


# ==========================================
# 7. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🐦 Tweet NLP</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Twitter Sentiment Analysis'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# 8. SIDEBAR
# ==========================================

st.sidebar.title("🐦 Tweet NLP")

page = st.sidebar.radio(
    "Navigation",
    [
        "Single Tweet",
        "Batch Analysis",
        "About Model"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Model Information")

st.sidebar.write("Framework: TensorFlow / Keras")
st.sidebar.write("Architecture: GRU-based")
st.sidebar.write("Max Length: 50")
st.sidebar.write("Vocabulary: 30,000")


# ==========================================
# 9. SINGLE TWEET ANALYSIS
# ==========================================

if page == "Single Tweet":

    st.subheader("Analyze a Tweet")

    tweet = st.text_area(
        "Enter your Tweet:",
        placeholder="Write your tweet here...",
        height=150
    )

    analyze = st.button("Analyze Sentiment")

    if analyze:

        if not tweet.strip():

            st.warning("Please enter a Tweet first.")

        else:

            with st.spinner("Analyzing your Tweet..."):

                label, confidence, probabilities = predict_sentiment(
                    tweet,
                    model,
                    tokenizer,
                    label_encoder
                )

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(
                    f'<div class="metric-card">'
                    f'<p>Predicted Sentiment</p>'
                    f'<div class="prediction">{label}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            with col2:

                st.markdown(
                    f'<div class="metric-card">'
                    f'<p>Confidence</p>'
                    f'<div class="prediction">{confidence:.2f}%</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            st.write("### Class Probabilities")

            probability_df = pd.DataFrame({
                "Sentiment": list(probabilities.keys()),
                "Probability (%)": list(probabilities.values())
            })

            st.bar_chart(
                probability_df.set_index("Sentiment")
            )

            with st.expander("View cleaned Tweet"):

                st.write(clean_text(tweet))


# ==========================================
# 10. BATCH ANALYSIS
# ==========================================

elif page == "Batch Analysis":

    st.subheader("Batch Tweet Analysis")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )

    if uploaded_file:

        df = pd.read_csv(uploaded_file)

        st.write("### Dataset Preview")

        st.dataframe(df.head(10), use_container_width=True)

        text_column = st.selectbox(
            "Select Tweet Column",
            df.columns
        )

        if st.button("Analyze All Tweets"):

            predictions = []
            confidences = []

            progress = st.progress(0)

            for index, tweet in enumerate(df[text_column]):

                if pd.isna(tweet) or not str(tweet).strip():

                    predictions.append("Empty")
                    confidences.append(0.0)

                else:

                    label, confidence, _ = predict_sentiment(
                        tweet,
                        model,
                        tokenizer,
                        label_encoder
                    )

                    predictions.append(label)
                    confidences.append(confidence)

                progress.progress(
                    (index + 1) / len(df)
                )

            df["Predicted_Sentiment"] = predictions
            df["Confidence"] = confidences

            st.success("Analysis completed!")

            st.write("### Results")

            st.dataframe(
                df,
                use_container_width=True
            )

            st.write("### Sentiment Distribution")

            counts = df[
                "Predicted_Sentiment"
            ].value_counts()

            st.bar_chart(counts)

            csv = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions",
                data=csv,
                file_name="tweet_predictions.csv",
                mime="text/csv"
            )


# ==========================================
# 11. ABOUT MODEL
# ==========================================

elif page == "About Model":

    st.subheader("About This Project")

    st.markdown("""
    ### Tweet Sentiment Analysis

    This project uses Deep Learning to classify Twitter
    posts into four sentiment categories.

    **Classes:**
    - Positive
    - Negative
    - Neutral
    - Irrelevant

    **Technology Stack:**
    - Python
    - TensorFlow / Keras
    - GRU / Deep Learning
    - NLTK / Text Preprocessing
    - Streamlit

    **NLP Pipeline:**

    1. Text Cleaning
    2. Tokenization
    3. Sequence Padding
    4. Deep Learning Prediction
    5. Sentiment Classification
    """)

    st.info(
        "The application uses your trained model "
        "and saved preprocessing artifacts."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center>Built with Python & Streamlit | Tweet NLP</center>",
    unsafe_allow_html=True
)
