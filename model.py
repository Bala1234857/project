import pandas as pd
import numpy as np
import re
import os
import sys

# Try to import nltk, install if not available
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
except ImportError:
    print("NLTK not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "nltk"])
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Download NLTK data
def download_nltk_data():
    """Download required NLTK data"""
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)
        print("NLTK data ready!")
    except Exception as e:
        print(f"Error downloading NLTK data: {e}")

download_nltk_data()

class SentimentAnalyzer:
    def __init__(self):
        self.vectorizer = None
        self.model = None
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def clean_text(self, text):
        """Clean and preprocess text"""
        if pd.isna(text):
            return ""
        
        text = str(text)
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        
        # Remove numbers and special characters (keep letters and spaces)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def preprocess_text(self, text):
        """Apply lemmatization and remove stopwords"""
        text = self.clean_text(text)
        
        if text.strip():
            words = text.split()
            words = [self.lemmatizer.lemmatize(word) for word in words 
                    if word not in self.stop_words and len(word) > 2]
            return ' '.join(words)
        
        return text
    
    def load_data(self, filepath='train.csv'):
        """Load and prepare training data with multiple encoding attempts"""
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252', 'utf-16']
        
        df = None
        for encoding in encodings:
            try:
                print(f"Trying encoding: {encoding}")
                df = pd.read_csv(filepath, encoding=encoding, on_bad_lines='skip')
                print(f"Successfully loaded with {encoding} encoding")
                break
            except Exception as e:
                print(f"Failed with {encoding}: {e}")
                continue
        
        if df is None:
            raise Exception(f"Could not load file with any encoding")
        
        print(f"Data loaded. Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Try to identify text and sentiment columns
        text_col = None
        label_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if 'text' in col_lower:
                text_col = col
            elif 'sentiment' in col_lower:
                label_col = col
        
        if text_col is None or label_col is None:
            # Use first two columns as fallback
            text_col = df.columns[0]
            label_col = df.columns[1]
            print(f"Using fallback columns: {text_col} for text, {label_col} for sentiment")
        
        # Get texts and labels
        texts = df[text_col].fillna('').astype(str).values
        labels = df[label_col].values
        
        print(f"Sample text: {texts[0][:100] if len(texts) > 0 else 'No text'}")
        print(f"Sample label: {labels[0] if len(labels) > 0 else 'No label'}")
        
        # Process texts
        processed_texts = []
        for text in texts:
            processed = self.preprocess_text(text)
            if processed.strip():  # Only keep non-empty texts
                processed_texts.append(processed)
        
        # Filter labels to match processed texts
        labels = labels[:len(processed_texts)]
        
        # Encode labels
        encoded_labels = []
        for label in labels:
            label_str = str(label).lower().strip()
            
            # Handle numeric labels (0,2,4 format from some datasets)
            if label_str in ['0', 'negative', 'neg']:
                encoded_labels.append(0)  # negative
            elif label_str in ['2', 'positive', 'pos']:
                encoded_labels.append(2)  # positive
            elif label_str in ['1', '4']:
                # 1 or 4 might be positive in some formats
                if label_str == '4':
                    encoded_labels.append(2)
                else:
                    encoded_labels.append(1)
            elif label_str in ['neutral', 'neut']:
                encoded_labels.append(1)  # neutral
            else:
                # Try to convert to int if possible
                try:
                    num = int(label_str)
                    if num == 4:
                        encoded_labels.append(2)
                    elif num == 0:
                        encoded_labels.append(0)
                    else:
                        encoded_labels.append(1)
                except:
                    encoded_labels.append(1)  # default to neutral
        
        encoded_labels = np.array(encoded_labels)
        
        print(f"Loaded {len(processed_texts)} samples")
        print(f"Class distribution: {np.bincount(encoded_labels)}")
        
        return processed_texts, encoded_labels
    
    def train(self, filepath='train.csv', model_type='logistic'):
        """Train the sentiment analysis model"""
        print("\n" + "="*50)
        print("Loading and preprocessing data...")
        print("="*50)
        
        try:
            X, y = self.load_data(filepath)
        except Exception as e:
            print(f"Error loading data: {e}")
            print("Creating dummy training data...")
            # Create dummy data for testing
            X = [
                "i love this it is amazing", "this is terrible i hate it", "it is okay nothing special",
                "very good product", "bad experience", "not bad could be better",
                "excellent service", "poor quality", "average product"
            ] * 20
            y = np.array([2, 0, 1, 2, 0, 1, 2, 0, 1] * 20)
        
        if len(X) < 10:
            print("Not enough data. Adding more samples...")
            X = X * 10
            y = np.tile(y, 10)[:len(X)]
        
        print(f"Training on {len(X)} samples")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create TF-IDF vectorizer
        print("\nCreating TF-IDF features...")
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            stop_words='english'
        )
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        print(f"Feature matrix shape: {X_train_vec.shape}")
        
        # Train model
        print(f"\nTraining Logistic Regression model...")
        self.model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        self.model.fit(X_train_vec, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print(f"Model Accuracy: {accuracy:.4f}")
        print(f"{'='*50}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['negative', 'neutral', 'positive']))
        
        return accuracy
    
    def predict(self, text):
        """Predict sentiment of a single text"""
        if not self.model or not self.vectorizer:
            raise ValueError("Model not trained. Call train() first.")
        
        processed = self.preprocess_text(text)
        vectorized = self.vectorizer.transform([processed])
        prediction = self.model.predict(vectorized)[0]
        
        sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        return sentiment_map[prediction]
    
    def predict_proba(self, text):
        """Get probability scores for each sentiment"""
        if not self.model or not self.vectorizer:
            raise ValueError("Model not trained. Call train() first.")
        
        processed = self.preprocess_text(text)
        vectorized = self.vectorizer.transform([processed])
        proba = self.model.predict_proba(vectorized)[0]
        
        sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        return {sentiment_map[i]: proba[i] for i in range(len(proba))}
    
    def save_model(self, model_path='sentiment_model.pkl', vectorizer_path='vectorizer.pkl'):
        """Save trained model and vectorizer"""
        joblib.dump(self.model, model_path)
        joblib.dump(self.vectorizer, vectorizer_path)
        print(f"\nModel saved to {model_path}")
        print(f"Vectorizer saved to {vectorizer_path}")
    
    def load_model(self, model_path='sentiment_model.pkl', vectorizer_path='vectorizer.pkl'):
        """Load trained model and vectorizer"""
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            print("Model loaded successfully")
            return True
        else:
            print("No saved model found")
            return False

def main():
    # Train the model
    analyzer = SentimentAnalyzer()
    
    # Try to load existing model first
    if not analyzer.load_model():
        # Train new model
        try:
            analyzer.train('train.csv', model_type='logistic')
            analyzer.save_model()
        except Exception as e:
            print(f"Error during training: {e}")
            print("Training on sample data instead...")
            analyzer.train(None, model_type='logistic')
            analyzer.save_model()
    
    # Test on some examples
    test_texts = [
        "I love this movie! It's amazing!",
        "This is terrible, I hate it.",
        "It's okay, nothing special.",
        "The product works well, very satisfied!",
        "What a disappointment, waste of money.",
        "I'm so happy today!",
        "Feeling sad and lonely",
        "This is interesting, I suppose."
    ]
    
    print("\n" + "="*50)
    print("Test Predictions:")
    print("="*50)
    
    for text in test_texts:
        sentiment = analyzer.predict(text)
        proba = analyzer.predict_proba(text)
        print(f"\nText: {text}")
        print(f"Sentiment: {sentiment}")
        print(f"Confidence: {proba}")
    
    # Interactive mode
    print("\n" + "="*50)
    print("Enter your own text to analyze (type 'quit' to exit):")
    print("="*50)
    
    while True:
        try:
            user_input = input("\nEnter text: ")
            if user_input.lower() == 'quit':
                break
            if user_input.strip():
                sentiment = analyzer.predict(user_input)
                proba = analyzer.predict_proba(user_input)
                print(f"Sentiment: {sentiment}")
                print(f"Confidence: {proba}")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

if __name__ == "__main__":
    main()