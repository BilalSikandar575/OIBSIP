# Task 1: Exploratory Data Analysis (EDA) on Retail Sales Data

**Intern:** Bilal Sikandar  
**Internship ID:** OIB/N2/IP7403  
**Program:** Oasis Infobyte Data Analytics Internship (`OIBSIP`)

## Objective
Perform exploratory data analysis on retail sales data to inspect data quality, track revenue trends across time, categories, and regions, and extract actionable business insights.

## Tech Stack
- Python (`pandas`, `numpy`, `matplotlib`, `seaborn`)

## Workflow & Key Steps
1. **Data Loading & Cleaning:** Handled missing values and duplicate rows, parsed date fields (`Year_Month`, `Day_of_Week`), standardized numeric columns, and verified `Total_Amount`.
2. **Summary Metrics:** Calculated total revenue, average order value (AOV), total units sold, and category/regional breakdowns.
3. **Visualization:** Generated charts saved under `outputs/` (such as `retail_sales_overview.png`).

## How to Run
```bash
python eda_retail_sales.py
