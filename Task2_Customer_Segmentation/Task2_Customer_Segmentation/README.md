---

### Task 2 (`Task2_Customer_Segmentation/README.md`) Ke Liye Ready Text
```markdown
# Task 2: Customer Segmentation Analysis (RFM & K-Means)

**Intern:** Bilal Sikandar  
**Internship ID:** OIB/N2/IP7403  
**Program:** Oasis Infobyte Data Analytics Internship (`OIBSIP`)

## Objective
Segment customers using Recency, Frequency, and Monetary (RFM) behavior along with K-Means clustering to support targeted marketing strategies.

## Tech Stack
- Python (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`)

## Workflow & Key Steps
1. **Data Cleaning & Aggregation:** Filtered invalid/cancelled records, computed order values, and built customer-level RFM and CLV metrics.
2. **Preprocessing:** Applied `log1p` transformation to skewed features and standardized with `StandardScaler`.
3. **Clustering & Profiling:** Used the Elbow Method to select clusters (`K = 4`), fitted `KMeans`, profiled customer segments, and plotted segment comparisons.

## How to Run
```bash
python customer_segmentation_rfm.py
