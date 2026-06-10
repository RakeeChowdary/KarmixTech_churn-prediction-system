"""
Customer Churn Prediction System
Master Training Pipeline
Orchestrates: Data → Cleaning → Features → NLP → ML → Evaluation → Save
"""

import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from src.utils.data_generator   import generate_customer_data, save_raw_data
from src.utils.data_cleaner     import DataCleaner
from src.utils.feature_engineer import FeatureEngineer
from src.nlp.sentiment_analyzer import SentimentAnalyzer
from src.models.ml_models       import ChurnModelTrainer
from src.visualization.eda_charts import ChurnVisualizer


def run_pipeline(n_customers: int = 5000, generate_new: bool = True):
    start = time.time()
    print("=" * 65)
    print("  CUSTOMER CHURN PREDICTION SYSTEM — TRAINING PIPELINE")
    print("=" * 65)

    # ── Step 1: Data Collection ─────────────────────────────────────
    print("\n[1/7] 📦 DATA COLLECTION")
    raw_path = "data/raw/customers_raw.csv"
    if generate_new or not os.path.exists(raw_path):
        df_raw = generate_customer_data(n_customers)
        save_raw_data(df_raw, raw_path)
    else:
        df_raw = pd.read_csv(raw_path)
        print(f"  Loaded existing data: {df_raw.shape}")

    # ── Step 2: Data Cleaning ───────────────────────────────────────
    print("\n[2/7] 🧹 DATA CLEANING")
    cleaner   = DataCleaner()
    df_clean  = cleaner.clean_pipeline(df_raw.copy())
    cleaner.save_processed(df_clean, "data/processed/customers_clean.csv")

    # ── Step 3: Feature Engineering ────────────────────────────────
    print("\n[3/7] ⚙️  FEATURE ENGINEERING")
    fe      = FeatureEngineer()
    df_feat = fe.engineer_features(df_clean)

    # ── Step 4: NLP Analysis ────────────────────────────────────────
    print("\n[4/7] 🔤 NLP SENTIMENT ANALYSIS")
    nlp    = SentimentAnalyzer()
    df_nlp = nlp.analyze_dataframe(df_feat)
    df_nlp.to_csv("data/processed/customers_featured.csv", index=False)
    print(f"  ✅ Final dataset: {df_nlp.shape}")

    # ── Step 5: EDA Visualizations ──────────────────────────────────
    print("\n[5/7] 📊 EDA VISUALIZATIONS")
    viz      = ChurnVisualizer("visualizations")
    eda_paths = viz.generate_all_eda(df_nlp)
    print(f"  ✅ {len(eda_paths)} EDA charts generated")

    # ── Step 6: Model Training ──────────────────────────────────────
    print("\n[6/7] 🚀 MODEL TRAINING")
    feature_cols = fe.get_model_features(df_nlp) + nlp.get_nlp_features()
    trainer      = ChurnModelTrainer("models_saved")
    X_tr, X_te, y_tr, y_te = trainer.prepare_data(df_nlp, feature_cols)
    trainer.train_all(X_tr, X_te, y_tr, y_te)
    trainer.build_ensemble(X_tr, X_te, y_tr, y_te)
    trainer.save_models()

    # ── Step 7: Model Evaluation Charts ────────────────────────────
    print("\n[7/7] 📈 MODEL EVALUATION")
    summary_df   = trainer.get_summary_table()
    importance_df = trainer.get_feature_importance()
    model_paths  = viz.generate_model_charts(trainer.results, summary_df, importance_df)
    print(f"  ✅ {len(model_paths)} model charts generated")

    elapsed = time.time() - start
    print("\n" + "=" * 65)
    print(f"  ✅ PIPELINE COMPLETE  ({elapsed:.1f}s)")
    print(f"  🏆 Best Model : {trainer.best_name}")
    print(f"  📊 AUC Score  : {trainer.results[trainer.best_name]['roc_auc']:.4f}")
    print(f"  🎯 F1 Score   : {trainer.results[trainer.best_name]['f1']:.4f}")
    print(f"  📁 Outputs    : data/ | models_saved/ | visualizations/")
    print("=" * 65)

    print("\n📋 Model Comparison:")
    print(summary_df.to_string(index=False))

    return trainer, df_nlp, summary_df


if __name__ == "__main__":
    trainer, df, summary = run_pipeline(n_customers=5000, generate_new=True)

    