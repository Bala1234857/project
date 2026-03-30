"""Quick script to train and save the model using the provided dataset"""

import pandas as pd
from model import SentimentAnalyzer

def train_on_full_dataset():
    """Train model on the larger dataset if available"""
    analyzer = SentimentAnalyzer()
    
    # Try to use the larger dataset first
    try:
        print("Attempting to load training.1600000.processed.noemoticon.csv...")
        df = pd.read_csv('training.1600000.processed.noemoticon.csv', 
                         encoding='latin-1', 
                         header=None)
        df.columns = ['sentiment', 'id', 'date', 'flag', 'user', 'text']
        
        # Save as train.csv format for model.py
        df[['text', 'sentiment']].to_csv('train_large.csv', index=False)
        print(f"Loaded {len(df)} samples from large dataset")
        
        # Train on the large dataset
        analyzer.train('train_large.csv', model_type='logistic')
        analyzer.save_model()
        
    except FileNotFoundError:
        print("Large dataset not found, using train.csv instead...")
        try:
            analyzer.train('train.csv', model_type='logistic')
            analyzer.save_model()
        except Exception as e:
            print(f"Error: {e}")
            print("Please ensure train.csv is available in the current directory")
            return
    
    print("\nTraining complete! Model saved.")
    
    # Test the model
    test_texts = [
        "I love this!",
        "This is terrible",
        "It's okay I guess"
    ]
    
    print("\nTesting model:")
    for text in test_texts:
        sentiment = analyzer.predict(text)
        print(f"  '{text}' -> {sentiment}")

if __name__ == "__main__":
    train_on_full_dataset()