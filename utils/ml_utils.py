# utils/ml_utils.py: ML Pipeline for Stock Prediction
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
import tensorflow as tf  # For TF.Keras compatibility
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping
from joblib import dump, load
from nltk.sentiment.vader import SentimentIntensityAnalyzer  # Reuse from sentiment_utils
import warnings
warnings.filterwarnings('ignore')

# Global VADER for ratios (import if needed from sentiment_utils)
from .sentiment_analysis import sia  # Assumes same package

def engineer_features(df):
    """
    Engineer features from processed DataFrame (date, clean_transcript, next_direction, etc.).
    Intuition: Combines sentiment + price lags for X/y.
    """
    # Sentiment features (assume vader_score and finbert_score already computed)
    
    # Pos/Neg ratios with division-by-zero handling
    df['pos_ratio'] = df['clean_transcript'].apply(
        lambda x: len([w for w in x.split() if sia.polarity_scores(w)['compound'] > 0.05]) / len(x.split()) if x and x.split() else 0
    )
    df['neg_ratio'] = df['clean_transcript'].apply(
        lambda x: len([w for w in x.split() if sia.polarity_scores(w)['compound'] < -0.05]) / len(x.split()) if x and x.split() else 0
    )
    
    # Assume df has price columns (add via yfinance if not)
    if 'Close' not in df.columns:
        # Placeholder: Fetch or load prices
        pass
    df['MA5'] = df['Close'].rolling(5).mean()
    df['Volatility'] = df['Close'].pct_change().rolling(5).std()
    
    features = ['vader_score', 'finbert_score', 'pos_ratio', 'neg_ratio', 'MA5', 'Volatility']
    X = df[features].fillna(0)
    y_class = df['next_direction']  # Binary: 1=UP
    return X, y_class

def train_models(X, y_class):
    """
    Train baselines + LSTM. Saves to models/ folder.
    Intuition: Fit on split data; save for app loading.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Baselines
    models = {
        'rf': RandomForestClassifier(n_estimators=100, random_state=42),
        'lr': LogisticRegression(random_state=42)
    }
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        dump(model, f'../models/{name}_classifier.joblib')
    
    # LSTM (fixed: TF.Keras)
    X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
    lstm = Sequential([
        LSTM(50, activation='relu', input_shape=(1, X_train_scaled.shape[1])),
        Dense(1, activation='sigmoid')
    ])
    lstm.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    lstm.fit(X_train_lstm, y_train, epochs=50, batch_size=32, verbose=0)
    lstm.save('../models/lstm_classifier.h5')
    
    dump(scaler, '../models/scaler.joblib')
    
    # Quick eval
    rf = models['rf']
    y_pred = rf.predict(X_test_scaled)
    print(f"RF Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    return models, scaler

def predict_next_day(features_array):
    """
    Predict from new features (e.g., [vader, finbert, pos_ratio, ...]).
    Intuition: Load saved models for fast inference in app.
    """
    scaler = load('../models/scaler.joblib')
    features_scaled = scaler.transform(features_array.reshape(1, -1))
    
    rf = load('../models/rf_classifier.joblib')
    pred_rf = rf.predict(features_scaled)[0]
    
    lstm = load_model('../models/lstm_classifier.h5')  # Fixed: Now imported from TF.Keras
    pred_lstm = (lstm.predict(features_scaled.reshape(1, 1, -1)) > 0.5).astype(int)[0][0]
    
    direction = 'UP' if pred_rf == 1 else 'DOWN'
    return direction, pred_rf, pred_lstm