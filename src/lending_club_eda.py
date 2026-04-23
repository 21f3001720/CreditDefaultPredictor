# ============================================================
# Lending Club Loan Dataset - Exploratory Data Analysis (EDA)
# ============================================================
# Dataset: https://www.kaggle.com/datasets/wordsforthewise/lending-club
# To load: download 'accepted_2007_to_2018Q4.csv.gz' from Kaggle
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ── Plot styling ──────────────────────────────────────────────────────────────
plt.rcParams.update(
    {
        "figure.facecolor": "#0f1117",
        "axes.facecolor": "#1a1d27",
        "axes.edgecolor": "#3a3d50",
        "axes.labelcolor": "#c9cdd9",
        "xtick.color": "#8b8fa8",
        "ytick.color": "#8b8fa8",
        "text.color": "#e0e3f0",
        "grid.color": "#2a2d3e",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "figure.titlesize": 18,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.facecolor": "#1a1d27",
        "legend.edgecolor": "#3a3d50",
    }
)
PALETTE = ["#5e81f4", "#f47560", "#57c9a6", "#f4c842", "#c45cf4", "#f46b5e"]


# 0. LOAD DATA


def load_data(filepath: str, nrows: int = 200_000) -> pd.DataFrame:
    """
    Load the Lending Club CSV (or .csv.gz).
    Use nrows=None to load the full ~2.2 M row dataset.
    """
    print(f"Loading data from: {filepath}  (nrows={nrows}) ...")
    df = pd.read_csv(filepath, low_memory=False, nrows=nrows)
    print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
    return df



# 1. BASIC OVERVIEW


def basic_overview(df: pd.DataFrame) -> None:
    
    print("1. BASIC OVERVIEW")
    
    print(f"Rows    : {df.shape[0]:,}")
    print(f"Columns : {df.shape[1]}")
    print(f"\nDtypes:\n{df.dtypes.value_counts()}\n")
    print("First 5 rows:")
    print(df.head())
    print("\nBasic statistics (numeric):")
    print(df.describe().T.to_string())



# 2. MISSING VALUES


def missing_values_analysis(df: pd.DataFrame) -> None:
    
    print("2. MISSING VALUES ANALYSIS")
    

    missing = (
        df.isnull()
        .sum()
        .reset_index()
        .rename(columns={"index": "column", 0: "missing_count"})
    )
    missing["missing_pct"] = missing["missing_count"] / len(df) * 100
    missing = missing[missing["missing_count"] > 0].sort_values(
        "missing_pct", ascending=False
    )

    print(f"Columns with missing data: {len(missing)}")
    print(missing.to_string(index=False))

    # Visualise top-30 missing
    top30 = missing.head(30)
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(top30["column"], top30["missing_pct"], color="#5e81f4", alpha=0.85)
    ax.set_xlabel("Missing %")
    ax.set_title("Top-30 Columns by Missing Value %")
    ax.invert_yaxis()
    for bar, val in zip(bars, top30["missing_pct"]):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=8, color="#c9cdd9")
    plt.tight_layout()
    plt.savefig(r".\plots\missing_values.png", dpi=150)
    plt.show()
    print("  → Saved: missing_values.png")



# 3. TARGET VARIABLE — loan_status


def loan_status_analysis(df: pd.DataFrame) -> None:
    
    print("3. LOAN STATUS DISTRIBUTION")
    

    counts = df["loan_status"].value_counts()
    pcts = df["loan_status"].value_counts(normalize=True) * 100
    summary = pd.DataFrame({"count": counts, "pct": pcts})
    print(summary.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bar chart
    axes[0].barh(counts.index, counts.values,
                 color=PALETTE[: len(counts)])
    axes[0].set_title("Loan Status — Count")
    axes[0].set_xlabel("Count")
    axes[0].invert_yaxis()

    # Pie chart
    axes[1].pie(
        pcts.values,
        labels=pcts.index,
        autopct="%1.1f%%",
        colors=PALETTE[: len(pcts)],
        startangle=140,
        pctdistance=0.8,
    )
    axes[1].set_title("Loan Status — Proportion")

    fig.suptitle("Loan Status Distribution", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(r".\plots\loan_status.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  → Saved: loan_status.png")



# 4. LOAN AMOUNT DISTRIBUTION


def loan_amount_analysis(df: pd.DataFrame) -> None:
    
    print("4. LOAN AMOUNT ANALYSIS")
    
    print(df["loan_amnt"].describe())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Histogram
    axes[0].hist(df["loan_amnt"].dropna(), bins=50, color="#5e81f4",
                 edgecolor="#0f1117", alpha=0.85)
    axes[0].set_title("Loan Amount — Distribution")
    axes[0].set_xlabel("Loan Amount ($)")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"${x/1000:.0f}K"))

    # Box plot by grade
    if "grade" in df.columns:
        order = sorted(df["grade"].dropna().unique())
        data_by_grade = [df.loc[df["grade"] == g, "loan_amnt"].dropna() for g in order]
        bp = axes[1].boxplot(data_by_grade, patch_artist=True, notch=False,
                             medianprops=dict(color="#f4c842", linewidth=2))
        for patch, c in zip(bp["boxes"], PALETTE * 3):
            patch.set_facecolor(c)
            patch.set_alpha(0.8)
        axes[1].set_xticklabels(order)
        axes[1].set_title("Loan Amount by Grade")
        axes[1].set_xlabel("Grade")
        axes[1].set_ylabel("Loan Amount ($)")
        axes[1].yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))

    # Cumulative distribution
    sorted_amnt = np.sort(df["loan_amnt"].dropna())
    cdf = np.arange(1, len(sorted_amnt) + 1) / len(sorted_amnt)
    axes[2].plot(sorted_amnt, cdf, color="#57c9a6", linewidth=1.5)
    axes[2].set_title("Loan Amount — CDF")
    axes[2].set_xlabel("Loan Amount ($)")
    axes[2].set_ylabel("Cumulative Probability")
    axes[2].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))

    fig.suptitle("Loan Amount Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\loan_amount.png", dpi=150)
    plt.show()
    print("  → Saved: loan_amount.png")



# 5. INTEREST RATE ANALYSIS


def interest_rate_analysis(df: pd.DataFrame) -> None:
    
    print("5. INTEREST RATE ANALYSIS")
    

    # Convert 'int_rate' from string "12.5%" → float 12.5
    if df["int_rate"].dtype == object:
        df["int_rate"] = df["int_rate"].str.replace("%", "").astype(float)

    print(df["int_rate"].describe())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Distribution
    axes[0].hist(df["int_rate"].dropna(), bins=60, color="#f47560",
                 edgecolor="#0f1117", alpha=0.85)
    axes[0].set_title("Interest Rate — Distribution")
    axes[0].set_xlabel("Interest Rate (%)")

    # By grade
    if "grade" in df.columns:
        order = sorted(df["grade"].dropna().unique())
        data_by_grade = [df.loc[df["grade"] == g, "int_rate"].dropna() for g in order]
        bp = axes[1].boxplot(data_by_grade, patch_artist=True,
                             medianprops=dict(color="#f4c842", linewidth=2))
        for patch, c in zip(bp["boxes"], PALETTE * 3):
            patch.set_facecolor(c)
            patch.set_alpha(0.8)
        axes[1].set_xticklabels(order)
        axes[1].set_title("Interest Rate by Grade")
        axes[1].set_xlabel("Grade")
        axes[1].set_ylabel("Interest Rate (%)")

    # By sub-grade (violin)
    if "sub_grade" in df.columns:
        sub_order = sorted(df["sub_grade"].dropna().unique())[:15]
        sub_df = df[df["sub_grade"].isin(sub_order)]
        pivot = [sub_df.loc[sub_df["sub_grade"] == sg, "int_rate"].dropna()
                 for sg in sub_order]
        vp = axes[2].violinplot(pivot, showmedians=True)
        for pc, c in zip(vp["bodies"], PALETTE * 5):
            pc.set_facecolor(c)
            pc.set_alpha(0.7)
        axes[2].set_xticks(range(1, len(sub_order) + 1))
        axes[2].set_xticklabels(sub_order, rotation=45, ha="right", fontsize=7)
        axes[2].set_title("Interest Rate by Sub-Grade (A1–C5)")
        axes[2].set_ylabel("Interest Rate (%)")

    fig.suptitle("Interest Rate Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\interest_rate.png", dpi=150)
    plt.show()
    print("  → Saved: interest_rate.png")



# 6. GRADE & SUBGRADE


def grade_analysis(df: pd.DataFrame) -> None:
    
    print("6. GRADE / SUB-GRADE ANALYSIS")
    

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Grade count
    grade_counts = df["grade"].value_counts().sort_index()
    axes[0].bar(grade_counts.index, grade_counts.values,
                color=PALETTE[: len(grade_counts)], alpha=0.85, edgecolor="#0f1117")
    axes[0].set_title("Loan Count by Grade")
    axes[0].set_xlabel("Grade")
    axes[0].set_ylabel("Count")
    axes[0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}K"))

    # Default rate by grade
    if "loan_status" in df.columns:
        df["is_default"] = df["loan_status"].isin(
            ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"]
        ).astype(int)
        default_by_grade = (
            df.groupby("grade")["is_default"]
            .mean()
            .sort_index() * 100
        )
        bars = axes[1].bar(default_by_grade.index, default_by_grade.values,
                           color=PALETTE[1], alpha=0.85, edgecolor="#0f1117")
        axes[1].set_title("Default Rate (%) by Grade")
        axes[1].set_xlabel("Grade")
        axes[1].set_ylabel("Default Rate (%)")
        for bar, val in zip(bars, default_by_grade):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.3,
                         f"{val:.1f}%", ha="center", fontsize=9, color="#c9cdd9")

    fig.suptitle("Grade Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\grade_analysis.png", dpi=150)
    plt.show()
    print("  → Saved: grade_analysis.png")



# 7. BORROWER PROFILE — DTI, ANNUAL INCOME, EMPLOYMENT


def borrower_profile(df: pd.DataFrame) -> None:
    
    print("7. BORROWER PROFILE")
    

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # DTI distribution
    dti = df["dti"].dropna()
    dti = dti[dti < 100]  # remove outliers
    axes[0, 0].hist(dti, bins=60, color="#57c9a6", edgecolor="#0f1117", alpha=0.85)
    axes[0, 0].set_title("Debt-to-Income Ratio (DTI)")
    axes[0, 0].set_xlabel("DTI (%)")

    # Annual income (log scale)
    income = df["annual_inc"].dropna()
    income = income[(income > 0) & (income < 1_000_000)]
    axes[0, 1].hist(np.log10(income), bins=60, color="#f4c842",
                    edgecolor="#0f1117", alpha=0.85)
    axes[0, 1].set_title("Annual Income (log₁₀ scale)")
    axes[0, 1].set_xlabel("log₁₀(Annual Income)")

    # Employment length
    if "emp_length" in df.columns:
        emp_order = [
            "< 1 year", "1 year", "2 years", "3 years", "4 years",
            "5 years", "6 years", "7 years", "8 years", "9 years", "10+ years",
        ]
        emp_counts = df["emp_length"].value_counts().reindex(emp_order).dropna()
        axes[1, 0].bar(range(len(emp_counts)), emp_counts.values,
                       color=PALETTE[4], alpha=0.85, edgecolor="#0f1117")
        axes[1, 0].set_xticks(range(len(emp_counts)))
        axes[1, 0].set_xticklabels(emp_counts.index, rotation=45, ha="right")
        axes[1, 0].set_title("Employment Length Distribution")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}K"))

    # Home ownership
    if "home_ownership" in df.columns:
        hw = df["home_ownership"].value_counts()
        axes[1, 1].pie(hw.values, labels=hw.index, autopct="%1.1f%%",
                       colors=PALETTE[: len(hw)], startangle=140)
        axes[1, 1].set_title("Home Ownership")

    fig.suptitle("Borrower Profile", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\borrower_profile.png", dpi=150)
    plt.show()
    print("  → Saved: borrower_profile.png")



# 8. LOAN PURPOSE


def loan_purpose_analysis(df: pd.DataFrame) -> None:
    
    print("8. LOAN PURPOSE ANALYSIS")
    

    purpose_counts = df["purpose"].value_counts()
    print(purpose_counts)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Count
    axes[0].barh(purpose_counts.index, purpose_counts.values,
                 color=PALETTE[0], alpha=0.85, edgecolor="#0f1117")
    axes[0].set_title("Loan Count by Purpose")
    axes[0].set_xlabel("Count")
    axes[0].invert_yaxis()
    axes[0].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}K"))

    # Default rate by purpose
    if "is_default" in df.columns:
        dr = df.groupby("purpose")["is_default"].mean() * 100
        dr = dr.sort_values(ascending=False)
        axes[1].barh(dr.index, dr.values, color=PALETTE[1], alpha=0.85,
                     edgecolor="#0f1117")
        axes[1].set_title("Default Rate (%) by Purpose")
        axes[1].set_xlabel("Default Rate (%)")
        axes[1].invert_yaxis()

    fig.suptitle("Loan Purpose Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\loan_purpose.png", dpi=150)
    plt.show()
    print("  → Saved: loan_purpose.png")



# 9. TEMPORAL TRENDS


def temporal_analysis(df: pd.DataFrame) -> None:
    
    print("9. TEMPORAL TRENDS")
    

    if "issue_d" not in df.columns:
        print("  'issue_d' column not found – skipping.")
        return

    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["issue_year"] = df["issue_d"].dt.year
    df["issue_month"] = df["issue_d"].dt.to_period("M").astype(str)

    monthly = df.groupby("issue_month").agg(
        loan_count=("loan_amnt", "count"),
        total_funded=("funded_amnt", "sum") if "funded_amnt" in df.columns
                     else ("loan_amnt", "sum"),
    ).reset_index()

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=False)

    # Monthly loan count
    axes[0].plot(monthly["issue_month"], monthly["loan_count"],
                 color="#5e81f4", linewidth=1.5)
    axes[0].fill_between(monthly["issue_month"], monthly["loan_count"],
                         alpha=0.2, color="#5e81f4")
    axes[0].set_title("Monthly Loan Origination Count")
    axes[0].set_ylabel("Count")
    step = max(1, len(monthly) // 12)
    axes[0].set_xticks(monthly["issue_month"][::step])
    axes[0].set_xticklabels(monthly["issue_month"][::step], rotation=45, ha="right")

    # Monthly total funded
    axes[1].plot(monthly["issue_month"], monthly["total_funded"] / 1e6,
                 color="#57c9a6", linewidth=1.5)
    axes[1].fill_between(monthly["issue_month"], monthly["total_funded"] / 1e6,
                         alpha=0.2, color="#57c9a6")
    axes[1].set_title("Monthly Total Loan Amount ($M)")
    axes[1].set_ylabel("Amount ($M)")
    axes[1].set_xticks(monthly["issue_month"][::step])
    axes[1].set_xticklabels(monthly["issue_month"][::step], rotation=45, ha="right")

    fig.suptitle("Loan Origination Over Time", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\temporal_trends.png", dpi=150)
    plt.show()
    print("  → Saved: temporal_trends.png")



# 10. CREDIT METRICS


def credit_metrics_analysis(df: pd.DataFrame) -> None:
    
    print("10. CREDIT METRICS ANALYSIS")
    

    numeric_credit_cols = [
        "fico_range_low", "fico_range_high", "open_acc", "total_acc",
        "revol_util", "revol_bal", "pub_rec", "delinq_2yrs",
    ]
    available = [c for c in numeric_credit_cols if c in df.columns]
    print(f"Available credit cols: {available}")
    print(df[available].describe().T)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for idx, col in enumerate(available[:8]):
        data = df[col].dropna()
        # Clip extreme outliers for visualisation
        p99 = data.quantile(0.99)
        data = data[data <= p99]
        axes[idx].hist(data, bins=50, color=PALETTE[idx % len(PALETTE)],
                       edgecolor="#0f1117", alpha=0.85)
        axes[idx].set_title(col)
        axes[idx].set_ylabel("Count")

    # Hide unused subplots
    for ax in axes[len(available):]:
        ax.set_visible(False)

    fig.suptitle("Credit Metric Distributions", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\credit_metrics.png", dpi=150)
    plt.show()
    print("  → Saved: credit_metrics.png")



# 11. CORRELATION HEATMAP


def correlation_heatmap(df: pd.DataFrame) -> None:
    
    print("11. CORRELATION HEATMAP")
    

    key_cols = [
        "loan_amnt", "funded_amnt", "int_rate", "installment", "annual_inc",
        "dti", "fico_range_low", "open_acc", "revol_bal", "revol_util",
        "total_acc", "delinq_2yrs", "pub_rec", "is_default",
    ]
    available = [c for c in key_cols if c in df.columns]
    corr = df[available].corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
        annot=True, fmt=".2f", linewidths=0.5,
        annot_kws={"size": 8, "color": "#e0e3f0"},
        ax=ax, cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(r".\plots\correlation_heatmap.png", dpi=150)
    plt.show()
    print("  → Saved: correlation_heatmap.png")



# 12. GEOGRAPHIC ANALYSIS (top states)


def geographic_analysis(df: pd.DataFrame) -> None:
    
    print("12. GEOGRAPHIC ANALYSIS")
    

    if "addr_state" not in df.columns:
        print("  'addr_state' not found – skipping.")
        return

    state_stats = (
        df.groupby("addr_state")
        .agg(
            loan_count=("loan_amnt", "count"),
            avg_loan=("loan_amnt", "mean"),
            avg_int_rate=("int_rate", "mean"),
            default_rate=("is_default", "mean") if "is_default" in df.columns
                         else ("loan_amnt", "count"),
        )
        .reset_index()
        .sort_values("loan_count", ascending=False)
    )
    print(state_stats.head(15).to_string(index=False))

    top15 = state_stats.head(15)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    axes[0].bar(top15["addr_state"], top15["loan_count"],
                color=PALETTE[0], alpha=0.85, edgecolor="#0f1117")
    axes[0].set_title("Top-15 States by Loan Count")
    axes[0].set_xlabel("State")
    axes[0].set_ylabel("Count")
    axes[0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}K"))

    axes[1].bar(top15["addr_state"], top15["avg_int_rate"],
                color=PALETTE[1], alpha=0.85, edgecolor="#0f1117")
    axes[1].set_title("Top-15 States — Avg Interest Rate")
    axes[1].set_xlabel("State")
    axes[1].set_ylabel("Avg Int Rate (%)")

    fig.suptitle("Geographic Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\geographic.png", dpi=150)
    plt.show()
    print("  → Saved: geographic.png")



# 13. DEFAULT ANALYSIS — Multi-factor


def default_analysis(df: pd.DataFrame) -> None:
    
    print("13. DEFAULT ANALYSIS")
    

    if "is_default" not in df.columns:
        print("  'is_default' column not computed – skipping.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Default rate by loan term
    if "term" in df.columns:
        dr_term = df.groupby("term")["is_default"].mean() * 100
        axes[0, 0].bar(dr_term.index, dr_term.values,
                       color=PALETTE[2], alpha=0.85, edgecolor="#0f1117")
        axes[0, 0].set_title("Default Rate by Loan Term")
        axes[0, 0].set_ylabel("Default Rate (%)")
        for i, (idx, val) in enumerate(dr_term.items()):
            axes[0, 0].text(i, val + 0.3, f"{val:.1f}%",
                            ha="center", color="#c9cdd9")

    # Default rate by home ownership
    if "home_ownership" in df.columns:
        dr_hw = df.groupby("home_ownership")["is_default"].mean() * 100
        dr_hw = dr_hw.sort_values(ascending=False)
        axes[0, 1].bar(dr_hw.index, dr_hw.values,
                       color=PALETTE[3], alpha=0.85, edgecolor="#0f1117")
        axes[0, 1].set_title("Default Rate by Home Ownership")
        axes[0, 1].set_ylabel("Default Rate (%)")

    # Int rate distribution: default vs non-default
    def_rates = df[df["is_default"] == 1]["int_rate"].dropna()
    non_def = df[df["is_default"] == 0]["int_rate"].dropna()
    axes[1, 0].hist(non_def, bins=50, alpha=0.6, color=PALETTE[0],
                    label="Non-Default", density=True)
    axes[1, 0].hist(def_rates, bins=50, alpha=0.6, color=PALETTE[1],
                    label="Default", density=True)
    axes[1, 0].set_title("Interest Rate: Default vs Non-Default")
    axes[1, 0].set_xlabel("Interest Rate (%)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend()

    # FICO vs Default
    fico_def = df[df["is_default"] == 1]["fico_range_low"].dropna()
    fico_non = df[df["is_default"] == 0]["fico_range_low"].dropna()
    axes[1, 1].hist(fico_non, bins=50, alpha=0.6, color=PALETTE[0],
                    label="Non-Default", density=True)
    axes[1, 1].hist(fico_def, bins=50, alpha=0.6, color=PALETTE[1],
                    label="Default", density=True)
    axes[1, 1].set_title("FICO Score: Default vs Non-Default")
    axes[1, 1].set_xlabel("FICO Range Low")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].legend()

    fig.suptitle("Default Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(r".\plots\default_analysis.png", dpi=150)
    plt.show()
    print("  → Saved: default_analysis.png")



# MAIN RUNNER


def run_full_eda(filepath: str, nrows: int = 200_000) -> pd.DataFrame:
    """
    Run the complete EDA pipeline and return the processed DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the Lending Club CSV or CSV.GZ file.
    nrows    : int
        Number of rows to load (use None for full dataset).

    Returns
    -------
    pd.DataFrame
        The processed DataFrame (includes engineered columns like is_default).
    """
    df = load_data(filepath, nrows)
    basic_overview(df)
    missing_values_analysis(df)
    loan_status_analysis(df)
    loan_amount_analysis(df)
    interest_rate_analysis(df)
    grade_analysis(df)          # creates df["is_default"]
    borrower_profile(df)
    loan_purpose_analysis(df)
    temporal_analysis(df)
    credit_metrics_analysis(df)
    correlation_heatmap(df)
    geographic_analysis(df)
    default_analysis(df)

    
    print("EDA COMPLETE — all plots saved to current directory.")
    
    return df



# ENTRY POINT


if __name__ == "__main__":
    # ── Change this path to your downloaded file ──────────────────────────────
    DATA_PATH = r"datasets\archive\accepted_2007_to_2018q4\accepted_2007_to_2018Q4.csv"   # or .csv
    # ─────────────────────────────────────────────────────────────────────────

    df = run_full_eda(DATA_PATH, nrows=200_000)
