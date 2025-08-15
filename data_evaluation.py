import pandas as pd
import joblib
from sklearn.metrics import classification_report
import streamlit as st
import os

# مسارات الملفات
MODEL_PATH = 'models/random_forest_model.joblib'
DATA_PATH = 'data/traffic_accidents_processed.csv'

@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_PATH)
        return df
    except FileNotFoundError:
        st.error("Processed dataset not found. Please run the preprocessing step first.")
        return None

@st.cache_data
def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        return model
    except FileNotFoundError:
        st.error("Model not found. Please run the training step first.")
        return None

def evaluate_model(model, X_test, y_test):
    st.title("Model Evaluation")

    if model is None or X_test is None or y_test is None:
        st.error("Model or test data not available.")
        return

    # إجراء التوقعات
    y_pred = model.predict(X_test)

    # عرض التقرير
    report = classification_report(y_test, y_pred, output_dict=True)
    st.subheader("Classification Report")
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df)

if __name__ == "__main__":
    evaluate_model(None, None, None)