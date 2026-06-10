"""
Customer Churn Prediction System
Data Collection & Generation Module
Generates realistic telecom customer data with behavioral patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

def generate_customer_data(n_customers: int = 5000) -> pd.DataFrame:
    """Generate realistic customer dataset with churn patterns."""

    print(f"🔄 Generating {n_customers} customer records...")

    customer_ids = [f"CUST_{str(i).zfill(6)}" for i in range(1, n_customers + 1)]

    # --- Demographics ---
    genders       = np.random.choice(["Male", "Female"], n_customers, p=[0.51, 0.49])
    senior_flags  = np.random.choice([0, 1], n_customers, p=[0.84, 0.16])
    partner_flags = np.random.choice([0, 1], n_customers, p=[0.52, 0.48])
    dependent_flags = np.random.choice([0, 1], n_customers, p=[0.70, 0.30])

    # --- Contract & Service ---
    contract_types   = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        n_customers, p=[0.55, 0.24, 0.21]
    )
    payment_methods  = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n_customers, p=[0.34, 0.23, 0.22, 0.21]
    )
    internet_services = np.random.choice(
        ["DSL", "Fiber optic", "No"],
        n_customers, p=[0.34, 0.44, 0.22]
    )
    phone_service     = np.random.choice([0, 1], n_customers, p=[0.10, 0.90])
    multiple_lines    = np.where(
        phone_service == 1,
        np.random.choice(["Yes", "No"], n_customers, p=[0.42, 0.58]),
        "No phone service"
    )

    # --- Add-on services ---
    def _addon(prob_yes=0.40, has_internet=None):
        if has_internet is not None:
            return np.where(
                has_internet == "No",
                "No internet service",
                np.where(np.random.random(n_customers) < prob_yes, "Yes", "No")
            )
        return np.random.choice(["Yes", "No"], n_customers, p=[prob_yes, 1 - prob_yes])

    online_security    = _addon(0.29, internet_services)
    online_backup      = _addon(0.34, internet_services)
    device_protection  = _addon(0.34, internet_services)
    tech_support       = _addon(0.29, internet_services)
    streaming_tv       = _addon(0.38, internet_services)
    streaming_movies   = _addon(0.39, internet_services)
    paperless_billing  = np.random.choice([0, 1], n_customers, p=[0.41, 0.59])

    # --- Tenure & Charges ---
    tenure = np.random.exponential(scale=30, size=n_customers).clip(1, 72).astype(int)

    base_charge = np.where(
        internet_services == "Fiber optic", np.random.uniform(70, 90, n_customers),
        np.where(internet_services == "DSL", np.random.uniform(45, 70, n_customers),
                 np.random.uniform(20, 40, n_customers))
    )
    contract_discount = np.where(contract_types == "Two year", 0.85,
                        np.where(contract_types == "One year",  0.93, 1.0))
    monthly_charges = (base_charge * contract_discount + np.random.normal(0, 3, n_customers)).clip(18, 119)
    total_charges   = (monthly_charges * tenure + np.random.normal(0, 50, n_customers)).clip(0)

    # --- Support tickets ---
    support_tickets      = np.random.poisson(1.5, n_customers)
    technical_tickets    = np.random.poisson(0.8, n_customers)

    # --- Usage metrics ---
    avg_monthly_calls     = np.random.normal(150, 60, n_customers).clip(0, 500).astype(int)
    avg_data_usage_gb     = np.where(
        internet_services != "No",
        np.random.exponential(20, n_customers).clip(0, 200),
        0
    )
    login_frequency       = np.random.poisson(8,  n_customers)
    complaint_count       = np.random.poisson(0.5, n_customers)

    # --- NLP: customer review sentiments ---
    positive_reviews = [
        "Great service, very satisfied with the connection speed.",
        "Excellent customer support, resolved my issue quickly.",
        "Happy with the package, good value for money.",
        "Reliable network, rarely face any connectivity issues.",
        "Smooth experience overall, would recommend to others."
    ]
    negative_reviews = [
        "Poor service quality, frequent outages.",
        "Customer support is terrible and unresponsive.",
        "Too expensive for the quality provided.",
        "Very disappointed with the constant billing errors.",
        "Thinking of switching to another provider soon."
    ]
    neutral_reviews = [
        "Service is okay, nothing exceptional.",
        "Average experience so far.",
        "Neither good nor bad, just fine.",
        "Haven't faced major issues but not impressed either.",
        "Standard service, meets basic requirements."
    ]

    # --- Churn probability (realistic business logic) ---
    churn_score = np.zeros(n_customers)
    churn_score += np.where(contract_types == "Month-to-month",  0.30,
                   np.where(contract_types == "One year",        0.10, 0.03))
    churn_score += np.where(internet_services == "Fiber optic",  0.10, 0.0)
    churn_score += np.where(payment_methods == "Electronic check", 0.08, 0.0)
    churn_score += np.where(tenure < 12,  0.15,
                   np.where(tenure < 24,  0.05, -0.05))
    churn_score += np.where(monthly_charges > 80, 0.10,
                   np.where(monthly_charges > 60, 0.05, 0.0))
    churn_score += np.where(online_security == "No",    0.06, -0.03)
    churn_score += np.where(tech_support    == "No",    0.05, -0.02)
    churn_score += support_tickets   * 0.04
    churn_score += complaint_count   * 0.08
    churn_score += np.where(senior_flags == 1, 0.05, 0.0)
    churn_score += np.where(partner_flags == 0, 0.03, 0.0)
    churn_score += np.random.normal(0, 0.05, n_customers)
    churn_prob   = 1 / (1 + np.exp(-churn_score * 3))
    churn_labels = (np.random.random(n_customers) < churn_prob).astype(int)

    # --- Assign review text based on churn ---
    reviews = []
    sentiments = []
    for c in churn_labels:
        if c == 1:
            r = random.choice(negative_reviews if random.random() < 0.7 else neutral_reviews)
            sentiments.append("Negative" if r in negative_reviews else "Neutral")
        else:
            r = random.choice(positive_reviews if random.random() < 0.6 else neutral_reviews)
            sentiments.append("Positive" if r in positive_reviews else "Neutral")
        reviews.append(r)

    # --- Signup / last_activity dates ---
    base_date = datetime(2024, 12, 31)
    signup_dates      = [base_date - timedelta(days=int(t * 30.5)) for t in tenure]
    last_activity_days = np.where(churn_labels == 1,
                                  np.random.randint(30, 180, n_customers),
                                  np.random.randint(1,  15,  n_customers))
    last_activity_dates = [base_date - timedelta(days=int(d)) for d in last_activity_days]

    df = pd.DataFrame({
        "customer_id":        customer_ids,
        "gender":             genders,
        "senior_citizen":     senior_flags,
        "partner":            partner_flags,
        "dependents":         dependent_flags,
        "tenure":             tenure,
        "phone_service":      phone_service,
        "multiple_lines":     multiple_lines,
        "internet_service":   internet_services,
        "online_security":    online_security,
        "online_backup":      online_backup,
        "device_protection":  device_protection,
        "tech_support":       tech_support,
        "streaming_tv":       streaming_tv,
        "streaming_movies":   streaming_movies,
        "contract":           contract_types,
        "paperless_billing":  paperless_billing,
        "payment_method":     payment_methods,
        "monthly_charges":    monthly_charges.round(2),
        "total_charges":      total_charges.round(2),
        "support_tickets":    support_tickets,
        "technical_tickets":  technical_tickets,
        "avg_monthly_calls":  avg_monthly_calls,
        "avg_data_usage_gb":  avg_data_usage_gb.round(2),
        "login_frequency":    login_frequency,
        "complaint_count":    complaint_count,
        "customer_review":    reviews,
        "review_sentiment":   sentiments,
        "signup_date":        [d.strftime("%Y-%m-%d") for d in signup_dates],
        "last_activity_date": [d.strftime("%Y-%m-%d") for d in last_activity_dates],
        "churn":              churn_labels,
    })

    # Inject 2% missing values (realistic)
    for col in ["monthly_charges", "total_charges", "avg_data_usage_gb"]:
        mask = np.random.random(n_customers) < 0.02
        df.loc[mask, col] = np.nan

    print(f"✅ Generated {n_customers} records | Churn rate: {churn_labels.mean():.1%}")
    return df


def save_raw_data(df: pd.DataFrame, path: str = "data/raw/customers_raw.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"💾 Raw data saved → {path}")


if __name__ == "__main__":
    df = generate_customer_data(5000)
    save_raw_data(df, "data/raw/customers_raw.csv")
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Churn rate: {df['churn'].mean():.2%}")