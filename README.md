# 🐦 Tweet NLP – Sentiment Analysis

An AI-powered Twitter Sentiment Analysis application built using Deep Learning and Streamlit.

## 📌 Project Overview

Tweet NLP is a Natural Language Processing project designed to analyze tweets and classify their sentiment into four categories:

- Positive
- Negative
- Neutral
- Irrelevant

The project uses a trained Deep Learning model to understand tweet text and predict its sentiment.

## 🚀 Features

- Single Tweet Sentiment Prediction.
- Batch Prediction using CSV files.
- Confidence Score for predictions.
- Sentiment Distribution Visualization.
- Downloadable Prediction Results.
- Interactive Streamlit Web Interface.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- NLP
- Pandas & NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## 🧠 NLP Pipeline

1. Text Cleaning and Preprocessing.
2. Tokenization.
3. Sequence Padding.
4. Deep Learning Model Inference.
5. Sentiment Classification.
6. Visualization of Prediction Results.

## 📂 Project Structure

```text
Tweet-NLP/
│   ├── tokenizer.pkl
│   └── label_encoder.pkl
│   └── best_model.keras
│   └── app.py
│   └── Notebook.py
├── README.md
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/Tweet-NLP.git
cd Tweet-NLP
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
streamlit run app.py
```

## 👨‍💻 Author

**Omar Adel**

AI Student | Machine Learning | Deep Learning | NLP

