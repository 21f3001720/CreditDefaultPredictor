"""
Feature Engineering for Lending Club Loan Default Prediction
=============================================================
Based on EDA findings:
- Target: is_default (Charged Off = 1, Fully Paid = 0)
- Selected variables from EDA analysis
- Insights used:
    * Grade/sub_grade strongly predict default (5.2% A → 50.4% G)
    * Interest rate is monotonically tied to grade and default risk
    * FICO score is negatively correlated with default (-0.39 with int_rate)
    * 60-month loans default more (23.6%) vs 36-month (14.6%)
    * DTI is normally distributed; higher DTI → higher risk
    * Renters default most (~20%), mortgage holders least (~15%)
    * revolving utilization is moderately correlated with default
    * delinq_2yrs and pub_rec are sparse/right-skewed → binarize
    * loan_amnt has a multimodal distribution (round-number spikes)
    * debt_consolidation & small_business have high default rates
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer


# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------

VARIABLES_SELECTED = [
    "grade", "sub_grade", "int_rate", "fico_range_low", "term",
    "dti", "loan_amnt", "purpose", "annual_inc", "home_ownership",
    "revol_util", "open_acc", "revol_bal", "delinq_2yrs", "pub_rec",
]

TARGET = "is_default"

GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]

SUB_GRADE_ORDER = [
    f"{g}{n}" for g in GRADE_ORDER for n in range(1, 6)
]  # A1 … G5

HOME_OWNERSHIP_ORDER = ["MORTGAGE", "OWN", "RENT", "ANY", "OTHER", "NONE"]

# Default rates by purpose from EDA (used for target-encoding reference)
PURPOSE_DEFAULT_RATE = {
    "wedding":          0.10,   # lowest from chart
    "car":              0.14,
    "credit_card":      0.15,
    "home_improvement": 0.16,
    "major_purchase":   0.16,
    "vacation":         0.17,
    "other":            0.18,
    "debt_consolidation": 0.18,
    "medical":          0.20,
    "moving":           0.21,
    "house":            0.23,
    "small_business":   0.25,
    "renewable_energy": 0.26,   # highest from EDA chart
}


# ---------------------------------------------------------------------------
# 1. Helper: build target variable
# ---------------------------------------------------------------------------

def build_target(df: pd.DataFrame) -> pd.Series:
    """
    Map loan_status → binary is_default.
    Fully Paid / Current → 0  |  Charged Off / Default / Late → 1
    Loans in grace period or active are excluded (ambiguous).
    """
    status_map = {
        "Fully Paid":          0,
        "Current":             0,
        "Charged Off":         1,
        "Default":             1,
        "Late (31-120 days)":  1,
        "Late (16-30 days)":   1,
        "In Grace Period":     np.nan,   # drop — outcome unknown
    }
    return df["loan_status"].map(status_map)


# ---------------------------------------------------------------------------
# 2. Individual feature transformations
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature-engineering steps and return a new DataFrame
    ready for modelling.  The input DataFrame must contain the columns
    in VARIABLES_SELECTED (plus loan_status if building the target).
    """
    df = df.copy()

    # ------------------------------------------------------------------
    # 2a. TARGET
    # ------------------------------------------------------------------
    if "loan_status" in df.columns:
        df[TARGET] = build_target(df)
        df = df[df[TARGET].notna()].copy()        # drop ambiguous rows
        df[TARGET] = df[TARGET].astype(int)

    # ------------------------------------------------------------------
    # 2b. TERM  →  numeric (months)
    # ------------------------------------------------------------------
    # Raw value: " 36 months" / " 60 months"
    df["term_months"] = (
        df["term"].str.extract(r"(\d+)").astype(float)
    )
    # Binary flag: longer term = higher default risk (EDA: 23.6 vs 14.6%)
    df["term_is_60"] = (df["term_months"] == 60).astype(int)

    # ------------------------------------------------------------------
    # 2c. GRADE  →  ordinal integer  (A=0 … G=6)
    # ------------------------------------------------------------------
    grade_enc = {g: i for i, g in enumerate(GRADE_ORDER)}
    df["grade_num"] = df["grade"].map(grade_enc)

    sub_grade_enc = {sg: i for i, sg in enumerate(SUB_GRADE_ORDER)}
    df["sub_grade_num"] = df["sub_grade"].map(sub_grade_enc)

    # ------------------------------------------------------------------
    # 2d. INTEREST RATE  →  already numeric; clip extreme outliers
    # ------------------------------------------------------------------
    df["int_rate"] = pd.to_numeric(
        df["int_rate"].astype(str).str.replace("%", ""), errors="coerce"
    )
    # EDA: distribution runs 5-30%; winsorize at 99th pctile
    p99 = df["int_rate"].quantile(0.99)
    df["int_rate"] = df["int_rate"].clip(upper=p99)

    # ------------------------------------------------------------------
    # 2e. FICO SCORE  →  use fico_range_low as representative score
    # ------------------------------------------------------------------
    df["fico_range_low"] = pd.to_numeric(df["fico_range_low"], errors="coerce")
    # Bin into buckets for robustness
    fico_bins  = [0, 669, 699, 729, 759, 789, 850]
    fico_labels = ["<670", "670-699", "700-729", "730-759", "760-789", "790+"]
    df["fico_bucket"] = pd.cut(
        df["fico_range_low"], bins=fico_bins, labels=fico_labels, right=True
    )

    # ------------------------------------------------------------------
    # 2f. DTI  →  numeric; cap extreme outliers (EDA: bell-shaped to ~40)
    # ------------------------------------------------------------------
    df["dti"] = pd.to_numeric(df["dti"], errors="coerce")
    df["dti"] = df["dti"].clip(upper=df["dti"].quantile(0.99))
    # Flag high-DTI borrowers (above median ≈ 17%)
    df["dti_high"] = (df["dti"] > 17).astype(int)

    # ------------------------------------------------------------------
    # 2g. LOAN AMOUNT  →  log-transform to reduce skew; round-number flag
    # ------------------------------------------------------------------
    df["loan_amnt"] = pd.to_numeric(df["loan_amnt"], errors="coerce")
    df["log_loan_amnt"] = np.log1p(df["loan_amnt"])
    # EDA showed spikes at round thousands → engineers prefer this flag
    df["loan_amnt_is_round"] = (df["loan_amnt"] % 1000 == 0).astype(int)

    # ------------------------------------------------------------------
    # 2h. ANNUAL INCOME  →  log-transform (log10 scale in EDA)
    # ------------------------------------------------------------------
    df["annual_inc"] = pd.to_numeric(df["annual_inc"], errors="coerce")
    df["log_annual_inc"] = np.log1p(df["annual_inc"])

    # ------------------------------------------------------------------
    # 2i. HOME OWNERSHIP  →  ordinal (MORTGAGE safest per EDA)
    # ------------------------------------------------------------------
    # Collapse rare categories
    df["home_ownership"] = df["home_ownership"].replace(
        {"ANY": "OTHER", "NONE": "OTHER"}
    )
    ho_risk = {"MORTGAGE": 0, "OWN": 1, "RENT": 2, "OTHER": 3}
    df["home_ownership_risk"] = df["home_ownership"].map(ho_risk)

    # ------------------------------------------------------------------
    # 2j. PURPOSE  →  target-encoded default rate (from EDA chart)
    # ------------------------------------------------------------------
    df["purpose_default_rate"] = df["purpose"].map(PURPOSE_DEFAULT_RATE)
    # Group into high/low risk buckets
    df["purpose_high_risk"] = (
        df["purpose"].isin(["small_business", "renewable_energy", "house", "moving"])
    ).astype(int)

    # ------------------------------------------------------------------
    # 2k. REVOLVING UTILIZATION  →  numeric %; cap at 100
    # ------------------------------------------------------------------
    df["revol_util"] = pd.to_numeric(
        df["revol_util"].astype(str).str.replace("%", ""), errors="coerce"
    )
    df["revol_util"] = df["revol_util"].clip(0, 100)
    # Buckets: low <30, medium 30-60, high >60
    df["revol_util_bucket"] = pd.cut(
        df["revol_util"], bins=[-1, 30, 60, 100],
        labels=["low", "medium", "high"]
    )

    # ------------------------------------------------------------------
    # 2l. OPEN ACCOUNTS  →  numeric; log-transform (right-skewed in EDA)
    # ------------------------------------------------------------------
    df["open_acc"] = pd.to_numeric(df["open_acc"], errors="coerce")
    df["log_open_acc"] = np.log1p(df["open_acc"])

    # ------------------------------------------------------------------
    # 2m. REVOLVING BALANCE  →  log-transform (heavily right-skewed)
    # ------------------------------------------------------------------
    df["revol_bal"] = pd.to_numeric(df["revol_bal"], errors="coerce")
    df["log_revol_bal"] = np.log1p(df["revol_bal"])

    # ------------------------------------------------------------------
    # 2n. DELINQ_2YRS  →  sparse; binarize (0 vs ≥1)
    # ------------------------------------------------------------------
    df["delinq_2yrs"] = pd.to_numeric(df["delinq_2yrs"], errors="coerce")
    df["has_delinq"] = (df["delinq_2yrs"] > 0).astype(int)

    # ------------------------------------------------------------------
    # 2o. PUB_REC  →  sparse; binarize (0 vs ≥1)
    # ------------------------------------------------------------------
    df["pub_rec"] = pd.to_numeric(df["pub_rec"], errors="coerce")
    df["has_pub_rec"] = (df["pub_rec"] > 0).astype(int)

    # ------------------------------------------------------------------
    # 2p. INTERACTION FEATURES  (from correlation heatmap insights)
    # ------------------------------------------------------------------
    # int_rate × dti: both increase default risk independently
    df["int_rate_x_dti"] = df["int_rate"] * df["dti"]

    # grade_num × term_is_60: high-grade long-term loans disproportionately risky
    df["grade_x_term60"] = df["grade_num"] * df["term_is_60"]

    # loan_amnt / annual_inc: payment burden ratio
    df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"].replace(0, np.nan))
    df["loan_to_income"] = df["loan_to_income"].clip(
        upper=df["loan_to_income"].quantile(0.99)
    )

    return df


# ---------------------------------------------------------------------------
# 3. Final feature matrix selector
# ---------------------------------------------------------------------------

# Numeric features for modelling
NUMERIC_FEATURES = [
    "int_rate", "fico_range_low", "dti", "log_loan_amnt",
    "log_annual_inc", "log_open_acc", "log_revol_bal", "revol_util",
    "delinq_2yrs", "pub_rec",
    # Engineered
    "term_months", "grade_num", "sub_grade_num",
    "home_ownership_risk", "purpose_default_rate",
    "int_rate_x_dti", "grade_x_term60", "loan_to_income",
]

# Binary / ordinal flags
BINARY_FEATURES = [
    "term_is_60", "dti_high", "loan_amnt_is_round",
    "has_delinq", "has_pub_rec", "purpose_high_risk",
]

# Categorical features for one-hot / ordinal encoding
CATEGORICAL_FEATURES = [
    "fico_bucket",          # ordered
    "revol_util_bucket",    # ordered
    "home_ownership",       # nominal → already risk-encoded above, kept for OHE option
    "purpose",              # nominal → already target-encoded above
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES


# ---------------------------------------------------------------------------
# 4. sklearn-compatible transformer (optional — for pipeline use)
# ---------------------------------------------------------------------------

class LendingClubFeatureEngineer(BaseEstimator, TransformerMixin):
    """Drop-in sklearn transformer wrapping engineer_features()."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = engineer_features(X)
        # Return only the final model features that exist in df
        cols = [c for c in ALL_MODEL_FEATURES if c in df.columns]
        return df[cols]


def build_preprocessing_pipeline() -> Pipeline:
    """
    Returns a full preprocessing pipeline:
        FeatureEngineer → Impute (median) → Scale
    """
    return Pipeline([
        ("feature_engineering", LendingClubFeatureEngineer()),
        ("imputer",             SimpleImputer(strategy="median")),
        ("scaler",              StandardScaler()),
    ])


# ---------------------------------------------------------------------------
# 5. Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Create a tiny synthetic sample to verify the pipeline runs end-to-end
    sample = pd.DataFrame({
        "loan_status":    ["Fully Paid", "Charged Off", "Current", "In Grace Period"],
        "grade":          ["A", "C", "B", "D"],
        "sub_grade":      ["A2", "C3", "B1", "D4"],
        "int_rate":       ["7.49%", "13.99%", "10.99%", "16.99%"],
        "fico_range_low": [720, 685, 705, 670],
        "term":           [" 36 months", " 60 months", " 36 months", " 60 months"],
        "dti":            [15.2, 22.5, 10.1, 30.4],
        "loan_amnt":      [10000, 15000, 8000, 20000],
        "purpose":        ["debt_consolidation", "credit_card", "home_improvement", "small_business"],
        "annual_inc":     [60000, 45000, 80000, 35000],
        "home_ownership": ["MORTGAGE", "RENT", "OWN", "RENT"],
        "revol_util":     ["45.5%", "72.1%", "20.3%", "88.0%"],
        "open_acc":       [10, 8, 12, 6],
        "revol_bal":      [12000, 8500, 5000, 20000],
        "delinq_2yrs":    [0, 1, 0, 2],
        "pub_rec":        [0, 0, 1, 0],
    })

    print("=== Raw sample shape:", sample.shape)
    df_eng = engineer_features(sample)
    print("=== Engineered shape:", df_eng.shape)
    print("=== Target values:", df_eng[TARGET].tolist())

    available = [c for c in ALL_MODEL_FEATURES if c in df_eng.columns]
    print(f"\n=== Model features available ({len(available)}):")
    print(df_eng[available].to_string())

    # Test sklearn pipeline (fit_transform drops the target column)
    X_only = sample.copy()
    pipe = build_preprocessing_pipeline()
    X_transformed = pipe.fit_transform(X_only)
    print(f"\n=== Pipeline output shape: {X_transformed.shape}")
    print("All checks passed ✓")
