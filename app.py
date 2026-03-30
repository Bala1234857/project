from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os
import re

app = Flask(__name__)

class SentimentAnalyzer:
    def __init__(self):
        self.vectorizer = None
        self.model = None
        
    def clean_text(self, text):
        """Clean and preprocess text"""
        if pd.isna(text):
            return ""
        
        text = str(text)
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = ' '.join(text.split())
        return text
    
    def preprocess_text(self, text):
        """Basic preprocessing without NLTK"""
        text = self.clean_text(text)
        return text
    
    def load_model(self, model_path='sentiment_model.pkl', vectorizer_path='vectorizer.pkl'):
        """Load trained model and vectorizer"""
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            try:
                self.model = joblib.load(model_path)
                self.vectorizer = joblib.load(vectorizer_path)
                print("Model loaded successfully")
                return True
            except Exception as e:
                print(f"Error loading model: {e}")
                return False
        return False
    
    def predict(self, text):
        """Predict sentiment of a single text"""
        if not self.model or not self.vectorizer:
            return "Model not loaded"
        
        try:
            processed = self.preprocess_text(text)
            vectorized = self.vectorizer.transform([processed])
            prediction = self.model.predict(vectorized)[0]
            
            sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
            return sentiment_map.get(prediction, 'neutral')
        except Exception as e:
            print(f"Prediction error: {e}")
            return 'neutral'
    
    def predict_proba(self, text):
        """Get probability scores for each sentiment"""
        if not self.model or not self.vectorizer:
            return {'negative': 0.33, 'neutral': 0.34, 'positive': 0.33}
        
        try:
            processed = self.preprocess_text(text)
            vectorized = self.vectorizer.transform([processed])
            proba = self.model.predict_proba(vectorized)[0]
            
            sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
            result = {}
            for i in range(len(proba)):
                if i in sentiment_map:
                    result[sentiment_map[i]] = float(proba[i])
            
            # Ensure all sentiments are present
            for sent in ['negative', 'neutral', 'positive']:
                if sent not in result:
                    result[sent] = 0.0
            
            return result
        except Exception as e:
            print(f"Probability prediction error: {e}")
            return {'negative': 0.33, 'neutral': 0.34, 'positive': 0.33}

# Initialize analyzer
analyzer = SentimentAnalyzer()

# Try to load model
if not analyzer.load_model():
    print("="*50)
    print("Model not found!")
    print("Please run: python model.py")
    print("to train the model first.")
    print("="*50)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze sentiment of input text"""
    data = request.get_json()
    text = data.get('text', '')
    
    if not text or not text.strip():
        return jsonify({'error': 'Please enter some text'}), 400
    
    sentiment = analyzer.predict(text)
    probabilities = analyzer.predict_proba(text)
    
    return jsonify({
        'sentiment': sentiment,
        'probabilities': probabilities,
        'text': text
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'model_loaded': analyzer.model is not None})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Starting Sentiment Analysis Web App...")
    print("="*50)
    print("Open your browser and go to: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)