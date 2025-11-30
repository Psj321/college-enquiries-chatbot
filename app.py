from flask import Flask, request, jsonify, render_template
import pickle
from utils import clean_text

app = Flask(__name__)

# Load chatbot model
with open("chatbot_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    message = data.get("message", "")
    if not message.strip():
        return jsonify({"success": False, "reply": "Please type something."})
    
    try:
        # Clean input
        cleaned_msg = clean_text(message)
        # Predict response
        reply = model.predict([cleaned_msg])[0]
        return jsonify({"success": True, "reply": reply})
    except Exception as e:
        return jsonify({"success": False, "reply": f"Error: {str(e)}"})

if __name__ == "__main__":
    app.run(debug=True)
