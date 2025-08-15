import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

# إعدادات الأعمدة المستخدمة في الـ Preprocessing
INJURY_COLS = [
    'injuries_total', 'injuries_fatal', 'injuries_incapacitating',
    'injuries_non_incapacitating', 'injuries_reported_not_evident',
    'injuries_no_indication', 'num_units'
]

CAT_COLS = [
    'traffic_control_device', 'weather_condition', 'lighting_condition',
    'first_crash_type', 'trafficway_type', 'alignment', 'roadway_surface_cond',
    'road_defect', 'crash_type', 'intersection_related_i', 'damage',
    'prim_contributory_cause', 'most_severe_injury'
]

DATE_COL = 'crash_date'

# دالة تحديد الـ Outliers
def cap_outliers(series):
    lower = series.quantile(0.01)
    upper = series.quantile(0.99)
    return np.clip(series, lower, upper)

# دالة تحميل البيانات وتطبيق الـ Preprocessing
def load_and_preprocess_data(data_path='data/traffic_accidents.csv', display=False):
    try:
        # قراءة البيانات
        df = pd.read_csv(data_path)
        operations = {}

        if display:
            print("### Initial Data Preview")
            print(df.head())
            print("### Data Overview")
            print("Shape:", df.shape)
            print("Data Types:")
            print(df.dtypes)
            print("### Missing Values")
            print(df.isnull().sum())

        # التعامل مع القيم المفقودة
        df.dropna(subset=INJURY_COLS, inplace=True)
        for col in CAT_COLS:
            if col in df.columns:
                df[col].fillna('Unknown', inplace=True)
                operations[col] = operations.get(col, []) + ["Filled missing values with 'Unknown'"]

        # Outlier Treatment
        for col in INJURY_COLS:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                df[col] = cap_outliers(df[col])
                operations[col] = operations.get(col, []) + ["Capped outliers"]

        # Feature Engineering - Temporal Features
        if DATE_COL in df.columns:
            df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors='coerce')
            df['crash_month'] = df[DATE_COL].dt.month.fillna(0)
            df['crash_day'] = df[DATE_COL].dt.day.fillna(0)
            df['crash_year'] = df[DATE_COL].dt.year.fillna(0)
            operations[DATE_COL] = operations.get(DATE_COL, []) + ["Converted to datetime and extracted month, day, year"]

        # Categorical Encoding
        le = LabelEncoder()
        for col in CAT_COLS:
            if col in df.columns:
                df[col] = le.fit_transform(df[col].astype(str))
                operations[col] = operations.get(col, []) + ["Encoded with LabelEncoder"]

        # حفظ البيانات المعالجة
        os.makedirs('data', exist_ok=True)
        processed_file_path = 'data/traffic_accidents_processed.csv'
        df.to_csv(processed_file_path, index=False)
        if display:
            print(f"Processed dataset saved as {processed_file_path}")

        return df, operations

    except FileNotFoundError:
        if display:
            print("Dataset 'traffic_accidents.csv' not found in the current directory.")
        return None, 