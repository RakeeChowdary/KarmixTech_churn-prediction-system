"""
Customer Churn Prediction System
EDA & Visualization Module
Generates comprehensive charts and insights
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
warnings.filterwarnings("ignore")

# ── Aesthetic constants ─────────────────────────────────────────────────
PALETTE     = {"churn": "#E74C3C", "retain": "#2ECC71", "neutral": "#3498DB",
               "accent": "#9B59B6", "gold": "#F39C12"}
FONT_TITLE  = {"size": 16, "weight": "bold"}
FONT_LABEL  = {"size": 12}
BG_COLOR    = "#0F172A"   # dark navy
CARD_COLOR  = "#1E293B"
TEXT_COLOR  = "#E2E8F0"

plt.rcParams.update({
    "figure.facecolor":  BG_COLOR,
    "axes.facecolor":    CARD_COLOR,
    "axes.edgecolor":    "#334155",
    "axes.labelcolor":   TEXT_COLOR,
    "xtick.color":       TEXT_COLOR,
    "ytick.color":       TEXT_COLOR,
    "text.color":        TEXT_COLOR,
    "grid.color":        "#334155",
    "grid.alpha":        0.5,
    "font.family":       "DejaVu Sans",
})


class ChurnVisualizer:
    """Creates all EDA and model visualisation charts."""

    def __init__(self, output_dir: str = "visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _save(self, fig, name: str):
        path = os.path.join(self.output_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight",
                    facecolor=BG_COLOR, edgecolor="none")
        plt.close(fig)
        print(f"  💾 Saved: {path}")
        return path

    # ── 1. Churn Distribution ───────────────────────────────────────────
    def plot_churn_distribution(self, df: pd.DataFrame) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Customer Churn Overview", **FONT_TITLE, color=TEXT_COLOR)

        counts = df["churn"].value_counts()
        labels = ["Retained", "Churned"]
        colors = [PALETTE["retain"], PALETTE["churn"]]

        # Pie
        axes[0].pie(counts, labels=labels, colors=colors, autopct="%1.1f%%",
                    startangle=90, textprops={"color": TEXT_COLOR})
        axes[0].set_title("Churn Split", color=TEXT_COLOR)

        # Bar with rate annotation
        bars = axes[1].bar(labels, counts, color=colors, width=0.5, edgecolor="#1E293B")
        for bar, cnt in zip(bars, counts):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                         f"{cnt:,}", ha="center", color=TEXT_COLOR, fontsize=11)
        axes[1].set_title("Count by Status", color=TEXT_COLOR)
        axes[1].set_ylabel("Customers", color=TEXT_COLOR)

        return self._save(fig, "01_churn_distribution.png")

    # ── 2. Numerical Feature Distributions ─────────────────────────────
    def plot_numerical_distributions(self, df: pd.DataFrame) -> str:
        num_cols = ["tenure", "monthly_charges", "total_charges", "avg_data_usage_gb"]
        num_cols = [c for c in num_cols if c in df.columns]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Numerical Feature Distributions by Churn", **FONT_TITLE, color=TEXT_COLOR)
        axes = axes.flatten()

        for i, col in enumerate(num_cols):
            for label, color in [(0, PALETTE["retain"]), (1, PALETTE["churn"])]:
                subset = df[df["churn"] == label][col].dropna()
                axes[i].hist(subset, bins=30, alpha=0.65, color=color, edgecolor="none",
                             label="Retained" if label == 0 else "Churned")
            axes[i].set_title(col.replace("_", " ").title(), color=TEXT_COLOR)
            axes[i].set_xlabel(col, color=TEXT_COLOR)
            axes[i].legend(facecolor=CARD_COLOR, labelcolor=TEXT_COLOR)

        return self._save(fig, "02_numerical_distributions.png")

    # ── 3. Churn Rate by Category ───────────────────────────────────────
    def plot_categorical_churn(self, df: pd.DataFrame) -> str:
        cat_cols = ["contract", "internet_service", "payment_method", "gender"]
        cat_cols = [c for c in cat_cols if c in df.columns]
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("Churn Rate by Key Categories", **FONT_TITLE, color=TEXT_COLOR)
        axes = axes.flatten()

        for i, col in enumerate(cat_cols):
            rates = df.groupby(col)["churn"].mean().sort_values(ascending=False)
            bars  = axes[i].bar(rates.index, rates.values * 100,
                                color=[PALETTE["churn"] if v > 0.3 else PALETTE["neutral"]
                                       for v in rates.values],
                                edgecolor="#1E293B")
            axes[i].axhline(df["churn"].mean() * 100, color=PALETTE["gold"],
                            linestyle="--", label=f"Avg {df['churn'].mean():.1%}")
            for bar, val in zip(bars, rates.values):
                axes[i].text(bar.get_x() + bar.get_width() / 2,
                             bar.get_height() + 0.5, f"{val:.1%}",
                             ha="center", color=TEXT_COLOR, fontsize=9)
            axes[i].set_title(col.replace("_", " ").title(), color=TEXT_COLOR)
            axes[i].set_ylabel("Churn Rate (%)", color=TEXT_COLOR)
            axes[i].tick_params(axis="x", rotation=20)
            axes[i].legend(facecolor=CARD_COLOR, labelcolor=TEXT_COLOR)

        return self._save(fig, "03_categorical_churn.png")

    # ── 4. Correlation Heatmap ──────────────────────────────────────────
    def plot_correlation_heatmap(self, df: pd.DataFrame) -> str:
        num_df = df.select_dtypes(include=[np.number]).drop(
            columns=["churn"], errors="ignore"
        ).iloc[:, :18]

        fig, ax = plt.subplots(figsize=(16, 12))
        fig.suptitle("Feature Correlation Heatmap", **FONT_TITLE, color=TEXT_COLOR)
        corr = num_df.corr()
        cmap = sns.diverging_palette(220, 20, as_cmap=True)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap=cmap, center=0, annot=False,
                    linewidths=0.3, ax=ax,
                    cbar_kws={"shrink": 0.8})
        ax.set_title("Pearson Correlation", color=TEXT_COLOR)
        ax.tick_params(colors=TEXT_COLOR)
        return self._save(fig, "04_correlation_heatmap.png")

    # ── 5. Tenure vs Monthly Charges Scatter ────────────────────────────
    def plot_tenure_vs_charges(self, df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(12, 7))
        for label, color, name in [(0, PALETTE["retain"], "Retained"),
                                   (1, PALETTE["churn"],  "Churned")]:
            sub = df[df["churn"] == label]
            ax.scatter(sub["tenure"], sub["monthly_charges"],
                       c=color, alpha=0.4, s=18, label=name)
        ax.set_xlabel("Tenure (months)", color=TEXT_COLOR)
        ax.set_ylabel("Monthly Charges ($)", color=TEXT_COLOR)
        ax.set_title("Tenure vs Monthly Charges by Churn Status", **FONT_TITLE, color=TEXT_COLOR)
        ax.legend(facecolor=CARD_COLOR, labelcolor=TEXT_COLOR)
        return self._save(fig, "05_tenure_vs_charges.png")

    # ── 6. Box Plots ────────────────────────────────────────────────────
    def plot_boxplots(self, df: pd.DataFrame) -> str:
        fig, axes = plt.subplots(1, 3, figsize=(16, 6))
        fig.suptitle("Feature Distribution by Churn (Box Plots)", **FONT_TITLE, color=TEXT_COLOR)
        cols = ["tenure", "monthly_charges", "support_tickets"]
        for ax, col in zip(axes, cols):
            if col not in df.columns: continue
            data = [df[df["churn"]==0][col].dropna(), df[df["churn"]==1][col].dropna()]
            bp   = ax.boxplot(data, patch_artist=True, notch=False,
                              boxprops=dict(facecolor=CARD_COLOR),
                              whiskerprops=dict(color=TEXT_COLOR),
                              medianprops=dict(color=PALETTE["gold"], linewidth=2))
            bp["boxes"][0].set_facecolor(PALETTE["retain"] + "88")
            bp["boxes"][1].set_facecolor(PALETTE["churn"]  + "88")
            ax.set_xticklabels(["Retained", "Churned"])
            ax.set_title(col.replace("_", " ").title(), color=TEXT_COLOR)
        return self._save(fig, "06_boxplots.png")

    # ── 7. Sentiment Distribution ───────────────────────────────────────
    def plot_sentiment_analysis(self, df: pd.DataFrame) -> str:
        if "nlp_sentiment" not in df.columns:
            return ""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("NLP Sentiment Analysis", **FONT_TITLE, color=TEXT_COLOR)

        sent_colors = {"Positive": PALETTE["retain"], "Neutral": PALETTE["neutral"],
                       "Negative": PALETTE["churn"]}
        counts = df["nlp_sentiment"].value_counts()
        axes[0].bar(counts.index, counts.values,
                    color=[sent_colors.get(s, PALETTE["neutral"]) for s in counts.index],
                    edgecolor="#1E293B")
        axes[0].set_title("Sentiment Distribution", color=TEXT_COLOR)
        axes[0].set_ylabel("Count", color=TEXT_COLOR)

        # Churn rate by sentiment
        sent_churn = df.groupby("nlp_sentiment")["churn"].mean()
        axes[1].bar(sent_churn.index, sent_churn.values * 100,
                    color=[sent_colors.get(s, PALETTE["neutral"]) for s in sent_churn.index],
                    edgecolor="#1E293B")
        axes[1].set_title("Churn Rate by Sentiment", color=TEXT_COLOR)
        axes[1].set_ylabel("Churn Rate (%)", color=TEXT_COLOR)
        axes[1].axhline(df["churn"].mean() * 100, color=PALETTE["gold"],
                        linestyle="--", label="Average")
        axes[1].legend(facecolor=CARD_COLOR, labelcolor=TEXT_COLOR)
        return self._save(fig, "07_sentiment_analysis.png")

    # ── 8. Feature Importance ───────────────────────────────────────────
    def plot_feature_importance(self, importance_df: pd.DataFrame) -> str:
        if importance_df.empty:
            return ""
        top = importance_df.head(15)
        fig, ax = plt.subplots(figsize=(12, 7))
        colors = [PALETTE["churn"] if i < 5 else PALETTE["neutral"]
                  if i < 10 else PALETTE["retain"] for i in range(len(top))]
        ax.barh(top["feature"][::-1], top["importance"][::-1],
                color=colors[::-1], edgecolor="#1E293B")
        ax.set_xlabel("Importance Score", color=TEXT_COLOR)
        ax.set_title("Top 15 Feature Importances (XGBoost)", **FONT_TITLE, color=TEXT_COLOR)
        return self._save(fig, "08_feature_importance.png")

    # ── 9. ROC Curves ───────────────────────────────────────────────────
    def plot_roc_curves(self, results: dict) -> str:
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = list(plt.cm.tab10.colors)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC=0.50)")
        for i, (name, metrics) in enumerate(results.items()):
            if metrics.get("fpr") and metrics.get("tpr"):
                ax.plot(metrics["fpr"], metrics["tpr"],
                        color=colors[i % len(colors)], linewidth=2,
                        label=f"{name} (AUC={metrics['roc_auc']:.3f})")
        ax.set_xlabel("False Positive Rate", color=TEXT_COLOR)
        ax.set_ylabel("True Positive Rate", color=TEXT_COLOR)
        ax.set_title("ROC Curves — All Models", **FONT_TITLE, color=TEXT_COLOR)
        ax.legend(facecolor=CARD_COLOR, labelcolor=TEXT_COLOR, fontsize=9)
        return self._save(fig, "09_roc_curves.png")

    # ── 10. Model Comparison ────────────────────────────────────────────
    def plot_model_comparison(self, summary_df: pd.DataFrame) -> str:
        metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
        metrics = [m for m in metrics if m in summary_df.columns]
        fig, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(len(summary_df))
        width = 0.14
        colors = [PALETTE["churn"], PALETTE["retain"], PALETTE["neutral"],
                  PALETTE["accent"], PALETTE["gold"]]
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax.bar(x + i * width, summary_df[metric], width, label=metric,
                   color=color, alpha=0.85, edgecolor="#1E293B")
        ax.set_xticks(x + width * (len(metrics) - 1) / 2)
        ax.set_xticklabels(summary_df["Model"], rotation=15, ha="right")
        ax.set_ylabel("Score", color=TEXT_COLOR)
        ax.set_title("Model Performance Comparison", **FONT_TITLE, color=TEXT_COLOR)
        ax.set_ylim(0.5, 1.0)
        ax.legend(facecolor=CARD_COLOR, labelcolor=TEXT_COLOR)
        return self._save(fig, "10_model_comparison.png")

    # ── 11. Confusion Matrix ────────────────────────────────────────────
    def plot_confusion_matrix(self, results: dict, model_name: str = None) -> str:
        name = model_name or (max(results, key=lambda k: results[k]["roc_auc"])
                              if results else None)
        if name is None or name not in results:
            return ""
        cm = np.array(results[name]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlGn",
                    xticklabels=["Retained", "Churned"],
                    yticklabels=["Retained", "Churned"],
                    ax=ax, cbar=True, linewidths=1)
        ax.set_title(f"Confusion Matrix — {name}", **FONT_TITLE, color=TEXT_COLOR)
        ax.set_xlabel("Predicted", color=TEXT_COLOR)
        ax.set_ylabel("Actual", color=TEXT_COLOR)
        return self._save(fig, "11_confusion_matrix.png")

    # ── Full EDA Suite ──────────────────────────────────────────────────
    def generate_all_eda(self, df: pd.DataFrame) -> list:
        print("\n📊 Generating EDA visualizations...")
        paths = []
        paths.append(self.plot_churn_distribution(df))
        paths.append(self.plot_numerical_distributions(df))
        paths.append(self.plot_categorical_churn(df))
        paths.append(self.plot_correlation_heatmap(df))
        paths.append(self.plot_tenure_vs_charges(df))
        paths.append(self.plot_boxplots(df))
        paths.append(self.plot_sentiment_analysis(df))
        return [p for p in paths if p]

    def generate_model_charts(self, results: dict, summary_df: pd.DataFrame,
                               importance_df: pd.DataFrame) -> list:
        print("\n📈 Generating model evaluation charts...")
        paths = []
        paths.append(self.plot_roc_curves(results))
        paths.append(self.plot_model_comparison(summary_df))
        paths.append(self.plot_confusion_matrix(results))
        paths.append(self.plot_feature_importance(importance_df))
        return [p for p in paths if p]


if __name__ == "__main__":
    import sys; sys.path.insert(0, ".")
    from src.utils.data_generator   import generate_customer_data
    from src.utils.data_cleaner     import DataCleaner
    from src.utils.feature_engineer import FeatureEngineer
    from src.nlp.sentiment_analyzer import SentimentAnalyzer

    df = generate_customer_data(2000)
    cleaner = DataCleaner();  df = cleaner.clean_pipeline(df.copy())
    fe = FeatureEngineer();   df = fe.engineer_features(df)
    nlp = SentimentAnalyzer(); df = nlp.analyze_dataframe(df)

    viz = ChurnVisualizer("visualizations")
    paths = viz.generate_all_eda(df)
    print(f"\n✅ {len(paths)} charts generated")