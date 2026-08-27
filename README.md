# Data Acquisition, Cleaning, and Exploratory Analysis — Week 1

## Overview
This repository contains the Week 1 deliverable for the Data Science project workflow: acquiring a public dataset, cleaning/preprocessing it, and performing exploratory data analysis (EDA) in Python.

**Dataset used:** [Titanic Passenger Data](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv) — a public dataset containing 891 passenger records from the Titanic, including demographics, ticket/fare details, and survival outcome.

## Contents
- `Week1_Data_Acquisition_Cleaning_EDA_Report.docx` — full report: methodology, cleaning rationale, code, visualizations, and insights.
- `analysis.py` — reproducible Python script that downloads the data, cleans it, computes summary statistics, and generates all visualizations.
- `titanic_raw.csv` — raw downloaded dataset (before cleaning).
- `titanic_clean.csv` — cleaned dataset (after preprocessing/feature engineering).
- `summary_stats.csv` — descriptive statistics of the cleaned dataset.
- `viz1_missing_values.png` — missing-value heatmap (raw data).
- `viz2_age_distribution.png` — Age distribution before/after imputation.
- `viz3_survival_by_class_sex.png` — survival rate by class and sex.
- `viz4_correlation_heatmap.png` — correlation matrix of numeric features.
- `viz5_fare_boxplot.png` — fare distribution/outliers by class.

## How to reproduce
```bash
pip install pandas numpy matplotlib seaborn
python analysis.py
```

## Key steps performed
1. **Data Acquisition** — downloaded directly via HTTP with `pandas.read_csv()`.
2. **Data Cleaning**
   - Checked and removed duplicate rows (0 found).
   - Imputed missing `Age` (177 missing) with the median (robust to skew).
   - Imputed missing `Embarked` (2 missing) with the mode.
   - Replaced the sparse `Cabin` column (77% missing) with a binary `CabinKnown` flag.
   - Corrected data types (`Survived`, `Pclass`, `Sex`, `Embarked` → categorical).
   - Engineered `FamilySize`, `IsAlone`, `AgeGroup`.
3. **Exploratory Data Analysis** — summary statistics, 5 visualizations (missingness heatmap, histograms, bar chart, correlation heatmap, boxplot).
4. **Documentation** — full write-up in the DOCX report with rationale for every cleaning decision and discussion of insights.

## Key insights
- Overall survival rate: **38.4%**. Female passengers survived at **74.2%** vs. **18.9%** for males.
- Survival by class: 1st = 63.0%, 2nd = 47.3%, 3rd = 24.2%.
- Fare shows strong right-skew with outliers concentrated in 1st class.
- Family size has a mild positive correlation with fare (r ≈ 0.22).

## Tools
Python · pandas · numpy · matplotlib · seaborn
