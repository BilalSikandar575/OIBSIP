import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Plot styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150

# Load dataset (replace with your Online Retail / e-commerce CSV or Excel path)
# Example: df = pd.read_csv("Online_Retail.csv", encoding="ISO-8859-1")
# For quick standalone testing without a file, you can generate a sample dataset:
np.random.seed(42)
n_tx = 5000
customers = [f"CUST_{i:04d}" for i in range(1, 601)]
dates = pd.date_range("2025-01-01", "2025-12-31", freq="h")

df = pd.DataFrame({
    "InvoiceNo": [f"INV_{np.random.randint(10000, 99999)}" for _ in range(n_tx)],
    "CustomerID": np.random.choice(
        customers,
        size=n_tx,
        p=np.linspace(2.0, 0.3, 600) / np.linspace(2.0, 0.3, 600).sum()
    ),
    "InvoiceDate": np.random.choice(dates, size=n_tx),
    "Quantity": np.random.choice(
        [1, 2, 3, 5, 10, -1],
        size=n_tx,
        p=[0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
    ),
    "UnitPrice": np.round(np.random.lognormal(mean=2.8, sigma=0.7, size=n_tx), 2)
})

# Inject a few missing values and duplicates to demonstrate cleaning
df.loc[np.random.choice(df.index, 40, replace=False), "CustomerID"] = np.nan
df = pd.concat([df, df.iloc[:25]], ignore_index=True)

print("Initial shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())
print("\nData types:\n", df.dtypes)

# --- Cleaning Steps ---
# 1. Drop rows without CustomerID (needed for customer-level segmentation)
df_clean = df.dropna(subset=["CustomerID"]).copy()

# 2. Ensure InvoiceDate is datetime and drop rows with invalid dates
df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"], errors="coerce")
df_clean = df_clean.dropna(subset=["InvoiceDate"])

# 3. Remove exact duplicate rows
df_clean = df_clean.drop_duplicates()

# 4. Filter out cancelled invoices (if InvoiceNo starts with 'C') and non-positive Quantity / UnitPrice
if "InvoiceNo" in df_clean.columns:
    df_clean = df_clean[~df_clean["InvoiceNo"].astype(str).str.startswith("C")]

df_clean = df_clean[(df_clean["Quantity"] > 0) & (df_clean["UnitPrice"] > 0)].copy()

# 5. Compute line-item total revenue
df_clean["TotalAmount"] = df_clean["Quantity"] * df_clean["UnitPrice"]

print("\nCleaned shape:", df_clean.shape)
print(df_clean.head())

# Transaction / Order-level aggregation (if multiple line items share an InvoiceNo)
if "InvoiceNo" in df_clean.columns:
    orders = (
        df_clean.groupby(["CustomerID", "InvoiceNo"], as_index=False)
        .agg(OrderDate=("InvoiceDate", "max"), OrderValue=("TotalAmount", "sum"))
    )
else:
    orders = df_clean.rename(columns={"InvoiceDate": "OrderDate", "TotalAmount": "OrderValue"})[
        ["CustomerID", "OrderDate", "OrderValue"]
    ]

# Reference snapshot date: 1 day after the last observed transaction
snapshot_date = orders["OrderDate"].max() + pd.Timedelta(days=1)

# Build customer-level RFM & CLV table
rfm = (
    orders.groupby("CustomerID")
    .agg(
        Recency=("OrderDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("OrderValue", "count"),
        Monetary=("OrderValue", "sum"),
        AvgOrderValue=("OrderValue", "mean"),
        FirstOrder=("OrderDate", "min"),
        LastOrder=("OrderDate", "max")
    )
)

# Historical CLV (total spend observed) and a simple annualized run-rate CLV estimate
obs_days = max((orders["OrderDate"].max() - orders["OrderDate"].min()).days, 1)
tenure_days = (rfm["LastOrder"] - rfm["FirstOrder"]).dt.days.clip(lower=1)

rfm["Historical_CLV"] = rfm["Monetary"]
rfm["Annualized_CLV"] = (rfm["Monetary"] / tenure_days) * 365.25

print("\nRFM & CLV summary:\n", rfm[["Recency", "Frequency", "Monetary", "AvgOrderValue", "Annualized_CLV"]].describe())

# --- Log transform skewed monetary/frequency features before scaling ---
features_for_clustering = pd.DataFrame(index=rfm.index)
features_for_clustering["Recency"] = rfm["Recency"]
features_for_clustering["Frequency_log"] = np.log1p(rfm["Frequency"])
features_for_clustering["Monetary_log"] = np.log1p(rfm["Monetary"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features_for_clustering)

# --- Elbow method to inspect cluster count ---
inertias = []
k_values = range(2, 9)
for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(list(k_values), inertias, marker="o")
ax.set_title("Elbow Method for K-Means")
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Inertia")
plt.tight_layout()
plt.show()

# --- Fit final K-Means model ---
k_opt = 4
kmeans = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
rfm["Cluster"] = kmeans.fit_predict(X_scaled)

cluster_profile = (
    rfm.groupby("Cluster")
    .agg(
        Customers=("Monetary", "count"),
        Avg_Recency_Days=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Avg_Order_Value=("AvgOrderValue", "mean"),
        Avg_Annualized_CLV=("Annualized_CLV", "mean")
    )
    .sort_values("Avg_Monetary", ascending=False)
)

print("\nCluster profiles:\n", cluster_profile.round(2))

# --- Quick visual check of segments ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Monetary",
    hue="Cluster",
    palette="tab10",
    alpha=0.75,
    ax=axes[0]
)
axes[0].set_yscale("log")
axes[0].set_title("Recency vs. Monetary Spend (Log Scale)")

sns.boxplot(
    data=rfm,
    x="Cluster",
    y="Frequency",
    palette="tab10",
    ax=axes[1]
)
axes[1].set_title("Order Frequency by Cluster")

plt.tight_layout()
plt.show()
