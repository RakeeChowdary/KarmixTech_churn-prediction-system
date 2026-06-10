"""
Customer Churn Prediction System
Machine Learning Models Module
Trains, evaluates, and compares multiple ML models
"""

import os, warnings, joblib, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
warnings.filterwarnings("ignore")


class ChurnModelTrainer:
    """Trains and evaluates multiple ML models for churn prediction."""

    def __init__(self, model_dir: str = "models_saved"):
        self.model_dir   = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.models      = {}
        self.results     = {}
        self.best_model  = None
        self.best_name   = None
        self.scaler      = StandardScaler()
        self.feature_cols = []

    # ─────────────────────────────────────
    # Data Prep
    # ─────────────────────────────────────
    def prepare_data(self, df: pd.DataFrame, feature_cols: list, target: str = "churn",
                     test_size: float = 0.2, apply_smote: bool = True):
        available = [c for c in feature_cols if c in df.columns and
                     df[c].dtype in [np.float64, np.int64, np.float32, np.int32]]
        self.feature_cols = available

        X = df[available].fillna(0)
        y = df[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # SMOTE to handle class imbalance
        if apply_smote and y_train.value_counts().min() > 5:
            sm = SMOTE(random_state=42, k_neighbors=5)
            X_train, y_train = sm.fit_resample(X_train, y_train)
            print(f"🔄 SMOTE applied → Training set: {X_train.shape[0]} samples")

        X_train = pd.DataFrame(self.scaler.fit_transform(X_train), columns=available)
        X_test  = pd.DataFrame(self.scaler.transform(X_test),      columns=available)

        print(f"📊 Train: {X_train.shape} | Test: {X_test.shape}")
        print(f"   Churn rate  – train: {y_train.mean():.2%} | test: {y_test.mean():.2%}")
        return X_train, X_test, y_train, y_test

    # ─────────────────────────────────────
    # Model Definitions
    # ─────────────────────────────────────
    def _define_models(self) -> dict:
        return {
            "Logistic Regression": LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced", random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=10, class_weight="balanced",
                random_state=42, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=5,
                random_state=42
            ),
            "XGBoost": xgb.XGBClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=6,
                scale_pos_weight=3, use_label_encoder=False,
                eval_metric="logloss", random_state=42, verbosity=0
            ),
            "LightGBM": lgb.LGBMClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=6,
                class_weight="balanced", random_state=42, verbosity=-1
            ),
            "Neural Network (MLP)": MLPClassifier(
                hidden_layer_sizes=(128, 64, 32), activation="relu",
                max_iter=300, random_state=42, early_stopping=True,
                validation_fraction=0.1
            ),
        }

    # ─────────────────────────────────────
    # Training & Evaluation
    # ─────────────────────────────────────
    def train_all(self, X_train, X_test, y_train, y_test) -> dict:
        models = self._define_models()
        print("\n🚀 Training models...")

        for name, model in models.items():
            print(f"  ⏳ {name}...", end=" ")
            try:
                model.fit(X_train, y_train)
                y_pred  = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

                metrics = {
                    "accuracy":  round(accuracy_score(y_test, y_pred), 4),
                    "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                    "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
                    "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
                    "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
                    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                    "classification_report": classification_report(y_test, y_pred, output_dict=True),
                    "fpr": None, "tpr": None, "thresholds_roc": None,
                    "precision_curve": None, "recall_curve": None,
                }

                fpr, tpr, thr = roc_curve(y_test, y_proba)
                metrics["fpr"] = fpr.tolist()
                metrics["tpr"] = tpr.tolist()
                metrics["thresholds_roc"] = thr.tolist()

                prec_c, rec_c, _ = precision_recall_curve(y_test, y_proba)
                metrics["precision_curve"] = prec_c.tolist()
                metrics["recall_curve"]    = rec_c.tolist()

                self.models[name]  = model
                self.results[name] = metrics
                print(f"✅  AUC={metrics['roc_auc']:.4f}  F1={metrics['f1']:.4f}")
            except Exception as e:
                print(f"❌  Error: {e}")

        self._select_best_model()
        return self.results

    def _select_best_model(self):
        if not self.results:
            return
        best = max(self.results, key=lambda k: self.results[k]["roc_auc"])
        self.best_name  = best
        self.best_model = self.models[best]
        print(f"\n🏆 Best model: {best} (AUC={self.results[best]['roc_auc']:.4f})")

    # ─────────────────────────────────────
    # Ensemble Voting
    # ─────────────────────────────────────
    def build_ensemble(self, X_train, X_test, y_train, y_test):
        print("\n🤝 Building ensemble model...")
        estimators = [
            ("xgb", self.models.get("XGBoost")),
            ("lgb", self.models.get("LightGBM")),
            ("rf",  self.models.get("Random Forest")),
        ]
        estimators = [(n, m) for n, m in estimators if m is not None]
        if len(estimators) < 2:
            print("⚠️  Not enough models for ensemble.")
            return

        ensemble = VotingClassifier(estimators=estimators, voting="soft")
        ensemble.fit(X_train, y_train)
        y_pred  = ensemble.predict(X_test)
        y_proba = ensemble.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy":  round(accuracy_score(y_test, y_pred),  4),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall":    round(recall_score(y_test, y_pred, zero_division=0),    4),
            "f1":        round(f1_score(y_test, y_pred, zero_division=0),        4),
            "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        fpr, tpr, thr = roc_curve(y_test, y_proba)
        metrics["fpr"] = fpr.tolist(); metrics["tpr"] = tpr.tolist()
        prec_c, rec_c, _ = precision_recall_curve(y_test, y_proba)
        metrics["precision_curve"] = prec_c.tolist(); metrics["recall_curve"] = rec_c.tolist()

        self.models["Ensemble (Voting)"]  = ensemble
        self.results["Ensemble (Voting)"] = metrics
        print(f"✅ Ensemble  AUC={metrics['roc_auc']:.4f}  F1={metrics['f1']:.4f}")

    # ─────────────────────────────────────
    # Feature Importance
    # ─────────────────────────────────────
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        model = self.models.get("XGBoost") or self.models.get("Random Forest")
        if model is None or not hasattr(model, "feature_importances_"):
            return pd.DataFrame()
        imp = pd.DataFrame({
            "feature":    self.feature_cols,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False).head(top_n)
        return imp

    # ─────────────────────────────────────
    # Persist / Load
    # ─────────────────────────────────────
    def save_models(self):
        for name, model in self.models.items():
            fname = name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            joblib.dump(model, f"{self.model_dir}/{fname}.pkl")
        joblib.dump(self.scaler, f"{self.model_dir}/scaler.pkl")
        with open(f"{self.model_dir}/results.json", "w") as f:
            # Serialise only scalar metrics
            slim = {k: {mk: mv for mk, mv in v.items()
                        if mk in ["accuracy","precision","recall","f1","roc_auc"]}
                    for k, v in self.results.items()}
            json.dump(slim, f, indent=2)
        json.dump(self.feature_cols, open(f"{self.model_dir}/feature_cols.json", "w"))
        print(f"💾 Models saved → {self.model_dir}/")

    def load_best(self):
        scaler = joblib.load(f"{self.model_dir}/scaler.pkl")
        feature_cols = json.load(open(f"{self.model_dir}/feature_cols.json"))
        results = json.load(open(f"{self.model_dir}/results.json"))
        best_name = max(results, key=lambda k: results[k]["roc_auc"])
        fname = best_name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        model = joblib.load(f"{self.model_dir}/{fname}.pkl")
        return model, scaler, feature_cols, best_name

    # ─────────────────────────────────────
    # Predict Single Customer
    # ─────────────────────────────────────
    def predict_customer(self, customer_data: dict) -> dict:
        if self.best_model is None:
            raise ValueError("No model trained yet.")
        row = pd.DataFrame([customer_data])[self.feature_cols].fillna(0)
        row_scaled = self.scaler.transform(row)
        churn_prob = self.best_model.predict_proba(row_scaled)[0][1]
        churn_pred = int(churn_prob > 0.5)
        risk = "High" if churn_prob > 0.7 else ("Medium" if churn_prob > 0.4 else "Low")
        return {
            "churn_probability": round(churn_prob, 4),
            "churn_prediction":  churn_pred,
            "risk_level":        risk,
        }

    def get_summary_table(self) -> pd.DataFrame:
        rows = []
        for name, m in self.results.items():
            rows.append({
                "Model":     name,
                "Accuracy":  m.get("accuracy"),
                "Precision": m.get("precision"),
                "Recall":    m.get("recall"),
                "F1 Score":  m.get("f1"),
                "ROC AUC":   m.get("roc_auc"),
            })
        return pd.DataFrame(rows).sort_values("ROC AUC", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    import sys; sys.path.insert(0, ".")
    from src.utils.data_generator  import generate_customer_data
    from src.utils.data_cleaner    import DataCleaner
    from src.utils.feature_engineer import FeatureEngineer
    from src.nlp.sentiment_analyzer import SentimentAnalyzer

    df = generate_customer_data(3000)
    cleaner = DataCleaner(); df = cleaner.clean_pipeline(df.copy())
    fe = FeatureEngineer();  df = fe.engineer_features(df)
    nlp = SentimentAnalyzer(); df = nlp.analyze_dataframe(df)

    feature_cols = fe.get_model_features(df) + nlp.get_nlp_features()

    trainer = ChurnModelTrainer()
    X_tr, X_te, y_tr, y_te = trainer.prepare_data(df, feature_cols)
    trainer.train_all(X_tr, X_te, y_tr, y_te)
    trainer.build_ensemble(X_tr, X_te, y_tr, y_te)
    trainer.save_models()
    print("\n📈 Results Summary:")
    print(trainer.get_summary_table().to_string(index=False))