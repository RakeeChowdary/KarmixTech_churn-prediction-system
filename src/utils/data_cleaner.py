"""
Customer Churn Prediction System
Data Cleaning & Preprocessing Module
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import os, warnings
warnings.filterwarnings("ignore")


class DataCleaner:
    """Handles all data cleaning and preprocessing steps."""

    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median")
        self.feature_cols = []
        self.categorical_cols = []
        self.numerical_cols = []
        self.cleaning_report = {}

    def load_data(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        print(f"📂 Loaded: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    def basic_report(self, df: pd.DataFrame) -> dict:
        report = {
            "shape": df.shape,
            "missing_values": df.isnull().sum().to_dict(),
            "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
            "duplicates": df.duplicated().sum(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "churn_rate": df["churn"].mean() if "churn" in df.columns else None,
        }
        self.cleaning_report["basic"] = report
        return report

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        df = df.drop_duplicates(subset=["customer_id"], keep="first")
        print(f"🔁 Duplicates removed: {before - len(df)}")
        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        # Numerical: median imputation
        num_cols_with_na = df.select_dtypes(include=[np.number]).columns[
            df.select_dtypes(include=[np.number]).isnull().any()
        ].tolist()
        for col in num_cols_with_na:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  ↳ Imputed '{col}' with median={median_val:.2f}")

        # Categorical: mode imputation
        cat_cols_with_na = df.select_dtypes(include=["object"]).columns[
            df.select_dtypes(include=["object"]).isnull().any()
        ].tolist()
        for col in cat_cols_with_na:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"  ↳ Imputed '{col}' with mode='{mode_val}'")

        print(f"✅ Missing values handled")
        return df

    def fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        # Convert binary Yes/No cols
        binary_map = {"Yes": 1, "No": 0}
        binary_cols = ["online_security", "online_backup", "device_protection",
                       "tech_support", "streaming_tv", "streaming_movies"]
        for col in binary_cols:
            if col in df.columns:
                df[col] = df[col].map(lambda x: 1 if x == "Yes" else (0 if x == "No" else -1))

        # Gender
        if "gender" in df.columns:
            df["gender_encoded"] = (df["gender"] == "Male").astype(int)

        # Parse dates
        for date_col in ["signup_date", "last_activity_date"]:
            if date_col in df.columns:
                df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

        print("✅ Data types fixed")
        return df

    def remove_outliers(self, df: pd.DataFrame, cols: list = None, z_thresh: float = 4.0) -> pd.DataFrame:
        if cols is None:
            cols = ["monthly_charges", "total_charges", "avg_data_usage_gb"]
        before = len(df)
        for col in cols:
            if col in df.columns:
                z = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z < z_thresh]
        print(f"🔍 Outliers removed: {before - len(df)} rows")
        return df.reset_index(drop=True)

    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        cat_cols = ["internet_service", "contract", "payment_method",
                    "multiple_lines", "review_sentiment"]
        for col in cat_cols:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    df[f"{col}_enc"] = le.transform(df[col].astype(str))
        print("✅ Categorical encoding done")
        return df

    def scale_features(self, df: pd.DataFrame, cols: list, fit: bool = True) -> pd.DataFrame:
        existing = [c for c in cols if c in df.columns]
        if fit:
            df[existing] = self.scaler.fit_transform(df[existing])
        else:
            df[existing] = self.scaler.transform(df[existing])
        print(f"✅ Scaled {len(existing)} numerical features")
        return df

    def clean_pipeline(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        print("\n🧹 Starting cleaning pipeline...")
        self.basic_report(df)
        df = self.remove_duplicates(df)
        df = self.handle_missing_values(df)
        df = self.fix_data_types(df)
        df = self.remove_outliers(df)
        df = self.encode_categoricals(df, fit=fit)
        print(f"\n✅ Cleaning complete → {df.shape}")
        return df

    def save_processed(self, df: pd.DataFrame, path: str = "data/processed/customers_clean.csv"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        print(f"💾 Processed data saved → {path}")

    def get_cleaning_summary(self) -> dict:
        return self.cleaning_report


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.utils.data_generator import generate_customer_data, save_raw_data

    df_raw = generate_customer_data(5000)
    save_raw_data(df_raw, "data/raw/customers_raw.csv")

    cleaner = DataCleaner()
    df_clean = cleaner.clean_pipeline(df_raw.copy())
    cleaner.save_processed(df_clean, "data/processed/customers_clean.csv")

    print("\n📊 Cleaning Summary:")
    report = cleaner.get_cleaning_summary()
    print(f"  Final churn rate: {df_clean['churn'].mean():.2%}")
    print(f"  Final shape: {df_clean.shape}")