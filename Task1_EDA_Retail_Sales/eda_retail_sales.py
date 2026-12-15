import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set clean publication-style defaults
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
sns.set_theme(style="whitegrid")


def load_or_generate_data(filepath: str = "retail_sales_data.csv") -> pd.DataFrame:
    """Load retail sales CSV if present; otherwise create a realistic sample dataset."""
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        print(f"Loaded dataset from '{filepath}' with shape {df.shape}.")
        return df

    print(f"'{filepath}' not found. Generating sample retail sales dataset for demonstration.")
    rng = np.random.default_rng(42)
    n_rows = 500

    dates = pd.date_range("2025-01-01", "2025-12-31", periods=n_rows)
    categories = ["Electronics", "Clothing", "Home & Kitchen", "Beauty", "Sports"]
    genders = ["Male", "Female"]
    regions = ["North", "South", "East", "West"]

    price_map = {
        "Electronics": (40, 800),
        "Clothing": (15, 120),
        "Home & Kitchen": (20, 250),
        "Beauty": (10, 90),
        "Sports": (18, 220),
    }

    chosen_cat = rng.choice(categories, size=n_rows, p=[0.22, 0.28, 0.20, 0.15, 0.15])
    quantities = rng.integers(1, 6, size=n_rows)
    unit_prices = np.array([
        round(rng.uniform(price_map[c][0], price_map[c][1]), 2) for c in chosen_cat
    ])
    total_amounts = np.round(quantities * unit_prices, 2)

    df = pd.DataFrame({
        "Transaction_ID": [f"TXN{10000 + i}" for i in range(n_rows)],
        "Date": dates,
        "Customer_ID": [f"CUST{rng.integers(100, 260)}" for _ in range(n_rows)],
        "Gender": rng.choice(genders, size=n_rows),
        "Age": rng.integers(18, 65, size=n_rows),
        "Region": rng.choice(regions, size=n_rows),
        "Product_Category": chosen_cat,
        "Quantity": quantities,
        "Price_per_Unit": unit_prices,
        "Total_Amount": total_amounts,
    })

    # Inject a few realistic missing/duplicate edge cases to test cleaning
    df.loc[rng.choice(n_rows, size=8, replace=False), "Age"] = np.nan
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, duplicates, and parse dates/time features."""
    df = df.copy()

    print("\n--- Initial Data Info ---")
    print("Shape before cleaning:", df.shape)
    print("Missing values before cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print("Duplicate rows before cleaning:", df.duplicated().sum())

    # Remove exact duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # Parse Date column if present
    date_cols = [c for c in df.columns if "date" in c.lower()]
    if date_cols:
        date_col = date_cols[0]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df["Year_Month"] = df[date_col].dt.to_period("M").astype(str)
        df["Day_of_Week"] = df[date_col].dt.day_name()

    # Standardize numeric columns
    for col in ["Quantity", "Price_per_Unit", "Total_Amount", "Age"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Recompute Total_Amount if Quantity and Price_per_Unit exist
    if {"Quantity", "Price_per_Unit"}.issubset(df.columns):
        df["Total_Amount"] = np.round(df["Quantity"] * df["Price_per_Unit"], 2)

    # Drop rows missing critical transaction fields
    critical_cols = [c for c in ["Quantity", "Price_per_Unit", "Total_Amount"] if c in df.columns]
    if critical_cols:
        df = df.dropna(subset=critical_cols).reset_index(drop=True)

    # Fill missing Age with median
    if "Age" in df.columns and df["Age"].isnull().any():
        df["Age"] = df["Age"].fillna(df["Age"].median())

    # Clean categorical whitespace if present
    for col in ["Gender", "Region", "Product_Category"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    print("\n--- Cleaned Data Info ---")
    print("Shape after cleaning:", df.shape)
    print("Remaining missing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
    return df


def summarize_sales(df: pd.DataFrame) -> None:
    """Print key sales KPIs and category/region breakdowns."""
    print("\n--- Sales Summary ---")
    print(f"Total Revenue: ${df['Total_Amount'].sum():,.2f}")
    print(f"Average Order Value (AOV): ${df['Total_Amount'].mean():,.2f}")
    print(f"Total Units Sold: {int(df['Quantity'].sum()):,}")

    if "Product_Category" in df.columns:
        cat_summary = (
            df.groupby("Product_Category", as_index=False)
            .agg(Revenue=("Total_Amount", "sum"), Units=("Quantity", "sum"), Orders=("Transaction_ID", "count"))
            .sort_values("Revenue", ascending=False)
        )
        print("\nRevenue by Product Category:\n", cat_summary.to_string(index=False))

    if "Region" in df.columns:
        reg_summary = (
            df.groupby("Region", as_index=False)
            .agg(Revenue=("Total_Amount", "sum"), Units=("Quantity", "sum"))
            .sort_values("Revenue", ascending=False)
        )
        print("\nRevenue by Region:\n", reg_summary.to_string(index=False))


def plot_sales_overview(df: pd.DataFrame, output_dir: str = "outputs") -> None:
    """Create, save at 300 DPI, and display summary charts during execution."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Revenue by Product Category
    if "Product_Category" in df.columns:
        cat_rev = (
            df.groupby("Product_Category")["Total_Amount"]
            .sum()
            .sort_values(ascending=True)
        )
        axes[0].barh(cat_rev.index, cat_rev.values, color=sns.color_palette("viridis", len(cat_rev)))
        axes[0].set_title("Total Revenue by Category")
        axes[0].set_xlabel("Revenue ($)")
        axes[0].set_ylabel("Category")

    # 2. Monthly Revenue Trend
    if "Year_Month" in df.columns:
        monthly_rev = df.groupby("Year_Month")["Total_Amount"].sum().sort_index()
        axes[1].plot(monthly_rev.index, monthly_rev.values, marker="o", linewidth=2, color="#1f77b4")
        axes[1].set_title("Monthly Revenue Trend")
        axes[1].set_xlabel("Year-Month")
        axes[1].set_ylabel("Revenue ($)")
        axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "retail_sales_overview.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved figure to '{save_path}'.")

    # Display plot interactively when script runs
    plt.show()
    plt.close(fig)


def main() -> None:
    raw_df = load_or_generate_data("retail_sales_data.csv")
    cleaned_df = clean_data(raw_df)
    summarize_sales(cleaned_df)
    plot_sales_overview(cleaned_df)


if __name__ == "__main__":
    main()
