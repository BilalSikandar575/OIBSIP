import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
sns.set_theme(style="whitegrid")

os.makedirs("outputs", exist_ok=True)

# 1. Load messy dataset (or generate a realistic messy dataset if no local CSV is present)
filepath = "messy_data.csv"
if os.path.exists(filepath):
    raw_df = pd.read_csv(filepath)
else:
    rng = np.random.default_rng(42)
    n = 500
    genders_raw = ["Male", "male", "M", "Female", "female", "F", None, "Unknown"]
    dates_raw = ["2025-01-15", "16/01/2025", "Jan 17, 2025", "2025/02/05", "bad-date", None]
    prices_raw = ["120.50", "$245.00", "85.0", "N/A", "4500.00", "9800.00", None]
    ages_raw = [22, 34, 45, 29, 150, -5, np.nan, 41]

    raw_df = pd.DataFrame({
        "Record_ID": rng.integers(1000, 1450, size=n),
        "Gender": rng.choice(genders_raw, size=n),
        "Signup_Date": rng.choice(dates_raw, size=n),
        "Age": rng.choice(ages_raw, size=n),
        "Monthly_Spend": rng.choice(prices_raw, size=n),
        "Visits_Per_Month": rng.choice([1, 2, 3, 5, 12, 45, np.nan], size=n),
    })
    raw_df = pd.concat([raw_df, raw_df.iloc[:15]], ignore_index=True)

df = raw_df.copy()

# 2. Data Quality Report (Before Cleaning)
nulls_before = df.isna().sum()
dups_before = int(df.duplicated().sum())

diag_dates = pd.to_datetime(df["Signup_Date"], format="mixed", errors="coerce") if "Signup_Date" in df.columns else pd.Series(dtype="datetime64[ns]")
diag_spend = pd.to_numeric(
    df["Monthly_Spend"].astype(str).str.replace(r"[^0-9.-]", "", regex=True),
    errors="coerce"
) if "Monthly_Spend" in df.columns else pd.Series(dtype="float64")
diag_age = pd.to_numeric(df["Age"], errors="coerce") if "Age" in df.columns else pd.Series(dtype="float64")

print("=== DATA QUALITY REPORT (BEFORE CLEANING) ===")
print(f"Total Rows: {len(df)} | Total Columns: {df.shape[1]}")
print("Null Count per Column:\n", nulls_before)
print(f"Duplicate Rows: {dups_before}")
print("Current Dtypes:\n", df.dtypes)
print(
    f"Range / Format Anomalies -> Invalid Dates: {int(diag_dates.isna().sum())}, "
    f"Non-numeric Spend strings: {int(diag_spend.isna().sum())}, "
    f"Implausible Ages (<0 or >100): {int(((diag_age < 0) | (diag_age > 100)).sum())}"
)

# 3. Duplicate Removal
rows_before_dedup = len(df)
df = df.drop_duplicates().reset_index(drop=True)
duplicates_removed = rows_before_dedup - len(df)
print(f"\nDuplicates removed: {duplicates_removed}")

# 4. Standardisation & Data Type Correction
if "Record_ID" in df.columns:
    df["Record_ID"] = df["Record_ID"].astype(str).str.strip()

if "Gender" in df.columns:
    gender_map = {
        "m": "Male", "male": "Male",
        "f": "Female", "female": "Female",
        "unknown": "Unknown", "nan": np.nan, "none": np.nan, "": np.nan
    }
    df["Gender"] = (
        df["Gender"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(gender_map)
        .fillna("Unknown")
        .astype(str)
    )

if "Signup_Date" in df.columns:
    df["Signup_Date"] = pd.to_datetime(df["Signup_Date"], format="mixed", errors="coerce")
    median_date = df["Signup_Date"].dropna().median()
    df["Signup_Date"] = df["Signup_Date"].fillna(median_date)

if "Monthly_Spend" in df.columns:
    df["Monthly_Spend"] = pd.to_numeric(
        df["Monthly_Spend"].astype(str).str.replace(r"[^0-9.-]", "", regex=True),
        errors="coerce"
    ).astype(float)

if "Age" in df.columns:
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df.loc[(df["Age"] < 10) | (df["Age"] > 100), "Age"] = np.nan
    df["Age"] = df["Age"].astype(float)

if "Visits_Per_Month" in df.columns:
    df["Visits_Per_Month"] = pd.to_numeric(df["Visits_Per_Month"], errors="coerce")
    df.loc[df["Visits_Per_Month"] < 0, "Visits_Per_Month"] = np.nan
    df["Visits_Per_Month"] = df["Visits_Per_Month"].astype(float)

# 5. Missing Data Handling (Median imputation for skewed continuous metrics)
for col in ["Age", "Monthly_Spend", "Visits_Per_Month"]:
    if col in df.columns and df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

# 6. Outlier Detection (IQR Method) & Capping Decision
outlier_summary = {}
for col in ["Monthly_Spend", "Visits_Per_Month"]:
    if col in df.columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = max(0.0, q1 - 1.5 * iqr)
        upper_bound = q3 + 1.5 * iqr
        n_outliers = int(((df[col] < lower_bound) | (df[col] > upper_bound)).sum())
        df[col] = np.clip(df[col], lower_bound, upper_bound).round(2)
        outlier_summary[col] = {
            "Q1": round(float(q1), 2),
            "Q3": round(float(q3), 2),
            "IQR": round(float(iqr), 2),
            "Upper_Bound": round(float(upper_bound), 2),
            "Outliers_Capped": n_outliers,
        }

print("\n=== IQR OUTLIER DETECTION & CAPPING ===")
for col, info in outlier_summary.items():
    print(f"{col}: {info}")

# 7. Before vs. After Summary Table
expected_dtypes = {
    "Record_ID": "object",
    "Gender": "object",
    "Signup_Date": "datetime64[ns]",
    "Age": "float64",
    "Monthly_Spend": "float64",
    "Visits_Per_Month": "float64",
}

def dtype_match_ratio(frame: pd.DataFrame, target_map: dict) -> str:
    matched = sum(str(frame[c].dtype) == target_map[c] for c in target_map if c in frame.columns)
    total = sum(1 for c in target_map if c in frame.columns)
    return f"{matched}/{total}"

comparison_table = pd.DataFrame({
    "Metric": [
        "Row Count",
        "Total Missing Cells",
        "Duplicate Rows",
        "Target Dtype Matches",
    ],
    "Before Cleaning": [
        len(raw_df),
        int(raw_df.isna().sum().sum()),
        int(raw_df.duplicated().sum()),
        dtype_match_ratio(raw_df, expected_dtypes),
    ],
    "After Cleaning": [
        len(df),
        int(df.isna().sum().sum()),
        int(df.duplicated().sum()),
        dtype_match_ratio(df, expected_dtypes),
    ],
})

print("\n=== BEFORE VS. AFTER SUMMARY TABLE ===")
print(comparison_table.to_string(index=False))
print("\nFinal Dtypes:\n", df.dtypes)

# 7.5 Visual Diagnostics (Save + Show Live)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

if "Monthly_Spend" in df.columns:
    sns.boxplot(data=df, y="Monthly_Spend", ax=axes[0], color="#4c72b0")
    axes[0].set_title("Monthly Spend Distribution (After IQR Capping)")
    axes[0].set_ylabel("Monthly Spend ($)")

if "Gender" in df.columns and "Monthly_Spend" in df.columns:
    gender_spend = df.groupby("Gender", as_index=False)["Monthly_Spend"].mean().sort_values("Monthly_Spend", ascending=False)
    sns.barplot(data=gender_spend, x="Gender", y="Monthly_Spend", ax=axes[1], palette="viridis")
    axes[1].set_title("Average Monthly Spend by Gender")
    axes[1].set_xlabel("Gender")
    axes[1].set_ylabel("Avg Monthly Spend ($)")

plt.tight_layout()
diag_plot_path = "outputs/cleaning_diagnostics.png"
plt.savefig(diag_plot_path, dpi=300, bbox_inches="tight")
print(f"\nDiagnostic plot saved to '{diag_plot_path}'.")
plt.show()
plt.close(fig)

# 8. Save Cleaned Dataset
cleaned_output_path = "outputs/cleaned_data.csv"
df.to_csv(cleaned_output_path, index=False)
print(f"\nCleaned dataset saved to '{cleaned_output_path}'.")
