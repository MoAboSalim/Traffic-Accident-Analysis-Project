"""
Project: Traffic Accidents Analysis
Description: Analyze traffic accident data to uncover patterns, visualize trends, 
and build predictive insights using Python and Streamlit.
"""
import streamlit as st
import os
import pandas as pd
import data_load_preprocessing as dlp
import data_visualization as dv
import data_train as dt
import data_evaluation as de

# Page configuration
st.set_page_config(page_title='Traffic Accidents Analysis', layout='wide', initial_sidebar_state='expanded')

# Directory setup
DATA_DIR = 'data'
MODEL_DIR = 'models'
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Sidebar
with st.sidebar:
    st.title("About the App")
    st.markdown("""
    This dashboard provides a complete workflow for analyzing traffic accidents data, including:
    - Data Preprocessing
    - Visualization
    - (Optional) Model Training
    - Evaluation
    """)
    st.markdown("---")
    st.caption(f"Last updated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} EEST")

# Main title
st.markdown("# 🚦 Traffic Accidents Analysis ")
st.markdown("A complete workflow for exploring, preprocessing, visualizing, and analyzing traffic accidents data.")

# Session state management
if 'model' not in st.session_state:
    st.session_state.model = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None

# Tabs with icons
tabs = st.tabs([
    "📁 Upload Data",
    "🧹 Preprocessing",
    "📊 Visualization",
    "🧠 Model Training",
    "✅ Evaluation"
])

# --- Upload Data ---
with tabs[0]:
    st.header('1. Upload Your Dataset')
    st.write("Upload your dataset in CSV format to begin.")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv", key="data_uploader")

    if uploaded_file:
        file_path = os.path.join(DATA_DIR, 'traffic_accidents.csv')
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        st.success("File uploaded successfully!")

        # Quick stats
        df = pd.read_csv(file_path)
        st.subheader("Quick Stats")
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", df.isnull().sum().sum())

        st.write("Data Preview:")
        st.dataframe(df.head())

# --- Preprocessing ---
with tabs[1]:
    st.header('2. Data Preprocessing')
    st.write("Apply steps like handling missing values and feature engineering.")
    if os.path.exists(os.path.join(DATA_DIR, 'traffic_accidents.csv')):
        if st.button("Run Preprocessing"):
            with st.spinner("Processing data..."):
                df, operations = dlp.load_and_preprocess_data(os.path.join(DATA_DIR, 'traffic_accidents.csv'), display=True)
            st.success("Data Preprocessing Completed!")
            st.subheader("Operations Performed")
            st.table(pd.DataFrame([(col, ", ".join(ops)) for col, ops in operations.items()], columns=["Column", "Operations"]))
            st.subheader("Processed Data Preview")
            st.dataframe(df.head())
    else:
        st.warning("Please upload the dataset first.")

# --- Visualization ---
with tabs[2]:
    st.header('3. Data Visualization')
    st.write("Visualize patterns and insights using interactive charts.")
    if os.path.exists(os.path.join(DATA_DIR, 'traffic_accidents_processed.csv')):
        if st.button("Generate Visualizations"):
            with st.spinner("Generating visualizations..."):
                dv.visualize_data()
            st.success("Visualizations Generated!")
    else:
        st.warning("Please complete preprocessing first.")

# --- Model Training ---
with tabs[3]:
    st.header('4. Model Training (Optional)')
    st.write("Train a machine learning model if needed.")
    if os.path.exists(os.path.join(DATA_DIR, 'traffic_accidents_processed.csv')):
        if st.button("Run Model Training"):
            with st.spinner("Training the model..."):
                st.session_state.model, st.session_state.X_test, st.session_state.y_test = dt.train_model()
            st.success("Model Training Completed!")
    else:
        st.warning("Please complete preprocessing first.")

# --- Evaluation ---
with tabs[4]:
    st.header('5. Model Evaluation')
    st.write("Evaluate your trained model.")
    if st.session_state.model is not None and st.session_state.X_test is not None and st.session_state.y_test is not None:
        if st.button("Run Evaluation"):
            with st.spinner("Evaluating the model..."):
                de.evaluate_model(st.session_state.model, st.session_state.X_test, st.session_state.y_test)
            st.success("Evaluation Completed!")
    else:
        st.warning("Please train the model first.")

# --- Footer ---
st.markdown("---")
st.markdown(f"© {pd.Timestamp.now().year} xAI. All rights reserved.")