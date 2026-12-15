# Task 3: Data Cleaning Pipeline

**Intern:** Bilal Sikandar  
**Internship ID:** OIB/N2/IP7403  
**Program:** Oasis Infobyte Data Analytics Internship (`OIBSIP`)

## Objective
Audit a messy dataset, document every cleaning decision, resolve missing values, duplicates, formatting inconsistencies, outliers, and data types, and save a clean, analysis-ready CSV file.

## Tech Stack
- Python (`pandas`, `numpy`)

## Cleaning Decisions & Workflow
1. **Data Quality Audit:** Inspected null counts per column, duplicate rows, current data types, invalid dates, non-numeric currency strings, and out-of-range ages before cleaning.
2. **Duplicate Removal:** Dropped exact duplicate rows and recorded how many duplicates were removed.
3. **Standardisation & Data Types:** Normalized `Gender` labels (`Male`, `Female`, `Unknown`), converted `Signup_Date` to `datetime64[ns]`, kept `Record_ID` as string, and cast numeric columns (`Age`, `Monthly_Spend`, `Visits_Per_Month`) to `float64`.
4. **Missing Value Handling:** Replaced implausible age/visit values with `NaN` where needed and applied **median imputation** to continuous numeric columns to avoid distortion from skewness.
5. **Outlier Detection & Capping:** Identified extreme upper values via the **IQR method** (`1.5 * IQR`) and capped them at upper bounds so records are retained without skewing summary statistics.
6. **Summary & Export:** Printed a before-vs-after comparison table and exported the clean dataset to `outputs/cleaned_data.csv`.

## How to Run
```bash
python data_cleaning.py
