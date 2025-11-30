# train_model.py
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils import clean_text
import os

MODEL_PATH = "chatbot_model.pkl"

def load_data(path="train.csv"):
    df = pd.read_csv(path, sep="|")
    df = df.dropna(subset=['question', 'answer'])
    df['question_clean'] = df['question'].astype(str).apply(clean_text)
    df['answer_clean'] = df['answer'].astype(str).str.strip()
    return df['question_clean'].tolist(), df['answer_clean'].tolist()

def train_and_save(X, y, model_path=MODEL_PATH):
    # Fit TF-IDF on questions
    vectorizer = TfidfVectorizer()
    X_tfidf = vectorizer.fit_transform(X)

    # Save both TF-IDF and Q&A
    model_data = {
        "vectorizer": vectorizer,
        "questions": X,
        "answers": y,
        "X_tfidf": X_tfidf
    }

    with open(model_path, "wb") as f:
        pickle.dump(model_data, f)

    print(f"Saved TF-IDF similarity model to {model_path}")

if __name__ == "__main__":
    X, y = load_data("train.csv")
    print(f"Number of questions: {len(X)}")
    print(f"Unique answers: {len(set(y))}")
    train_and_save(X, y)
