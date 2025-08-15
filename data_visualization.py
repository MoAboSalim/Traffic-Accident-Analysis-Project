import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

INJURY_COLS = [
    'injuries_total', 'injuries_fatal', 'injuries_incapacitating',
    'injuries_non_incapacitating', 'injuries_reported_not_evident',
    'injuries_no_indication', 'num_units'
]

@st.cache_data
def load_processed_data(data_path='data/traffic_accidents_processed.csv'):
    try:
        return pd.read_csv(data_path)
    except FileNotFoundError:
        st.error("Processed dataset not found. Please run the preprocessing step first.")
        return None

def visualize_data(df=None):
    if df is None:
        df = load_processed_data()
    if df is None:
        return

    # تحديد حجم العينة لتحسين الأداء
    if len(df) > 10000:
        df = df.sample(10000, random_state=42)
        st.write("Data sampled to 10,000 rows for visualization performance.")

    st.title("Data Visualization")

    visualizations = []
    if 'weather_condition' in df.columns:
        st.subheader("Distribution of Weather Conditions")
        st.write("Visualization: Count Plot")
        plt.figure(figsize=(12, 6))
        sns.countplot(data=df, x='weather_condition', order=df['weather_condition'].value_counts().index)
        plt.xticks(rotation=45)
        st.pyplot(plt.gcf())
        visualizations.append({"Column": "weather_condition", "Type": "Count Plot"})
        plt.close()

    if 'lighting_condition' in df.columns:
        st.subheader("Distribution of Lighting Conditions")
        st.write("Visualization: Count Plot")
        plt.figure(figsize=(12, 6))
        sns.countplot(data=df, x='lighting_condition', order=df['lighting_condition'].value_counts().index)
        plt.xticks(rotation=45)
        st.pyplot(plt.gcf())
        visualizations.append({"Column": "lighting_condition", "Type": "Count Plot"})
        plt.close()

    if 'first_crash_type' in df.columns:
        st.subheader("Top 10 First Crash Types")
        st.write("Visualization: Count Plot (Top 10)")
        plt.figure(figsize=(12, 6))
        sns.countplot(data=df, x='first_crash_type', order=df['first_crash_type'].value_counts().index[:10])
        plt.xticks(rotation=45)
        st.pyplot(plt.gcf())
        visualizations.append({"Column": "first_crash_type", "Type": "Count Plot (Top 10)"})
        plt.close()

    available_cols = [col for col in INJURY_COLS if col in df.columns]
    if available_cols:
        st.subheader("Boxplot of Injury Columns")
        st.write("Visualization: Box Plot")
        plt.figure(figsize=(14, 8))
        df[available_cols].boxplot()
        plt.xticks(rotation=45)
        st.pyplot(plt.gcf())
        visualizations.append({"Column": ", ".join(available_cols), "Type": "Box Plot"})
        plt.close()

    st.subheader("Correlation Heatmap")
    st.write("Visualization: Heatmap")
    numeric_cols = [col for col in INJURY_COLS if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
    if numeric_cols:
        plt.figure(figsize=(10, 8))
        sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
        st.pyplot(plt.gcf())
        visualizations.append({"Column": ", ".join(numeric_cols), "Type": "Heatmap"})
        plt.close()

    st.subheader("Visualization Summary")
    st.table(pd.DataFrame(visualizations))

if __name__ == "__main__":
    visualize_data()