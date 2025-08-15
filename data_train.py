import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import os

MODEL_PATH = 'models/random_forest_model.joblib'
FEATURES_PATH = 'models/model_features_list.txt'
DATA_PATH = 'data/traffic_accidents_processed.csv'

@st.cache_data
def load_data():
    try:
        return pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        st.error("Processed dataset not found. Please run the preprocessing step first.")
        return None

def train_model():
    df = load_data()
    if df is None:
        return None, None, None

    st.title("Model Training")

    if 'most_severe_injury' not in df.columns:
        st.error("Target column 'most_severe_injury' not found.")
        return None, None, None

    if len(df['most_severe_injury'].unique()) < 2:
        st.error("Target must have at least two classes.")
        return None, None, None

    # Drop crash_date if exists
    if 'crash_date' in df.columns:
        df = df.drop('crash_date', axis=1)

    X = df.drop('most_severe_injury', axis=1)
    y = df['most_severe_injury']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with st.spinner("Training the model..."):
        model = RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        # Cross-Validation
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy', n_jobs=-1)
        st.write("Cross-Validation Results (Accuracy):")
        st.write(f"Mean Accuracy: {scores.mean():.2f} (+/- {scores.std() * 2:.2f})")

    st.subheader("Model Details")
    st.write("Model Type: RandomForestClassifier")
    st.write(f"Parameters: n_estimators={model.n_estimators}, class_weight={model.class_weight}, random_state={model.random_state}, n_jobs={model.n_jobs}")

    # حفظ النموذج
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    st.success(f"Model trained and saved at {MODEL_PATH}")

    # حفظ قائمة الميزات
    with open(FEATURES_PATH, 'w') as f:
        for col in X.columns:
            f.write(f"{col}\n")
    st.success(f"Features list saved at {FEATURES_PATH}")

    return model, X_test, y_test

if __name__ == "__main__":
    train_model()