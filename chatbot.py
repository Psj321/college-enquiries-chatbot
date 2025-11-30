# chatbot.py
import pickle
from utils import clean_text
from sklearn.metrics.pairwise import cosine_similarity
import os

MODEL_PATH = "chatbot_model.pkl"

def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

if __name__ == "__main__":
    model_data = load_model()
    if model_data is None:
        print("Model not found. Run train_model.py")
        exit(1)

    print("JG University Chatbot (type 'exit' to quit)")
    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit", "bye"):
            print("Bot: Goodbye!")
            break
        cleaned = clean_text(q)
        user_vec = model_data["vectorizer"].transform([cleaned])
        sims = cosine_similarity(user_vec, model_data["X_tfidf"])
        idx = sims.argmax()
        reply = model_data["answers"][idx]
        print("Bot:", reply)
