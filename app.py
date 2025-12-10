from flask import Flask, render_template, request, jsonify
import joblib
import os
import sys

# Initialize Flask app
app = Flask(__name__)

# Load model and vectorizer
# We check if files exist, if not, we might need to train first or warn.
MODEL_PATH = 'model.joblib'
VECTORIZER_PATH = 'vectorizer.joblib'

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        print("Model and vectorizer loaded successfully.")
    else:
        print("Model files not found. Please run train_model.py first.")
        model = None
        vectorizer = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    vectorizer = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not vectorizer:
        return jsonify({'error': 'Model not loaded. Server configuration error.'}), 500

    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'No text provided.'}), 400

    try:
        # Preprocess and predict
        text_vec = vectorizer.transform([text])
        
        # Get probabilities
        # Check if model supports predict_proba
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(text_vec)[0]
            max_prob = max(probs)
            prediction = model.classes_[probs.argmax()]
        else:
            # Fallback for models without probability (though we wrap LinearSVC)
            prediction = model.predict(text_vec)[0]
            max_prob = 1.0 # Mock confidence availability

        return jsonify({
            'category': prediction,
            'confidence': f"{max_prob * 100:.1f}%"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
