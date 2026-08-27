"""
Week 1 Task: Data Acquisition, Cleaning, and Exploratory Analysis
Dataset: Titanic Passenger Data (public dataset)
Source: https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# -----------------------------------------------------------------------
# 1. DATA ACQUISITION
# -----------------------------------------------------------------------
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df_raw = pd.read_csv(url)
print("Raw shape:", df_raw.shape)
print(df_raw.dtypes)
print(df_raw.isna().sum())

df_raw.to_csv("titanic_raw.csv", index=False)

# -----------------------------------------------------------------------
# 2. DATA CLEANING
# -----------------------------------------------------------------------
df = df_raw.copy()

# 2.1 Duplicates
n_dupes = df.duplicated().sum()
df = df.drop_duplicates()

# 2.2 Missing values summary (before cleaning)
missing_before = df.isna().sum()
missing_pct_before = (missing_before / len(df) * 100).round(2)

# 2.3 Handle missing 'Age' -> median imputation (robust to outliers/skew)
median_age = df["Age"].median()
df["Age"] = df["Age"].fillna(median_age)

# 2.4 Handle missing 'Embarked' -> mode imputation (only 2 missing, categorical)
mode_embarked = df["Embarked"].mode()[0]
df["Embarked"] = df["Embarked"].fillna(mode_embarked)

# 2.5 Handle missing 'Cabin' -> mostly missing (~77%), create binary flag instead of imputing
df["CabinKnown"] = df["Cabin"].notna().astype(int)
df = df.drop(columns=["Cabin"])

# 2.6 Correct data types
df["Survived"] = df["Survived"].astype("category")
df["Pclass"] = df["Pclass"].astype("category")
df["Sex"] = df["Sex"].astype("category")
df["Embarked"] = df["Embarked"].astype("category")

# 2.7 Feature engineering for richer EDA
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teen", "Adult", "MidAge", "Senior"],
)

missing_after = df.isna().sum()

df.to_csv("titanic_clean.csv", index=False)

print("\nDuplicates removed:", n_dupes)
print("Median age used for imputation:", median_age)
print("Mode Embarked used for imputation:", mode_embarked)
print("\nMissing after cleaning:\n", missing_after)

# -----------------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# -----------------------------------------------------------------------
summary_stats = df.describe(include="all").transpose()
summary_stats.to_csv("summary_stats.csv")

survival_rate_overall = df["Survived"].astype(int).mean()
survival_by_sex = df.groupby("Sex", observed=True)["Survived"].apply(lambda s: s.astype(int).mean())
survival_by_class = df.groupby("Pclass", observed=True)["Survived"].apply(lambda s: s.astype(int).mean())
corr_numeric = df[["Age", "Fare", "FamilySize", "SibSp", "Parch"]].corr()

print("\nOverall survival rate:", round(survival_rate_overall, 3))
print("\nSurvival rate by sex:\n", survival_by_sex)
print("\nSurvival rate by class:\n", survival_by_class)

# -----------------------------------------------------------------------
# 4. VISUALIZATIONS
# -----------------------------------------------------------------------

# Viz 1: Missing values heatmap (BEFORE cleaning)
plt.figure(figsize=(8, 5))
sns.heatmap(df_raw.isna(), cbar=False, cmap="rocket_r", yticklabels=False)
plt.title("Missing Values Heatmap - Raw Titanic Dataset")
plt.tight_layout()
plt.savefig("viz1_missing_values.png", dpi=150)
plt.close()

# Viz 2: Age distribution (histogram) before vs after imputation
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.histplot(df_raw["Age"].dropna(), bins=30, kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title("Age Distribution (Before Imputation)")
sns.histplot(df["Age"], bins=30, kde=True, ax=axes[1], color="#55A868")
axes[1].set_title("Age Distribution (After Median Imputation)")
plt.tight_layout()
plt.savefig("viz2_age_distribution.png", dpi=150)
plt.close()

# Viz 3: Survival rate by sex and passenger class (bar chart)
plt.figure(figsize=(7, 5))
plot_df = df.copy()
plot_df["Survived_num"] = plot_df["Survived"].astype(int)
sns.barplot(data=plot_df, x="Pclass", y="Survived_num", hue="Sex", ci=None, palette="Set2")
plt.title("Survival Rate by Passenger Class and Sex")
plt.ylabel("Survival Rate")
plt.xlabel("Passenger Class")
plt.tight_layout()
plt.savefig("viz3_survival_by_class_sex.png", dpi=150)
plt.close()

# Viz 4: Correlation heatmap of numeric features
plt.figure(figsize=(6, 5))
sns.heatmap(corr_numeric, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Correlation Matrix - Numeric Features")
plt.tight_layout()
plt.savefig("viz4_correlation_heatmap.png", dpi=150)
plt.close()

# Viz 5: Fare distribution by class (boxplot) - outlier detection
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Pclass", y="Fare", palette="pastel")
plt.title("Fare Distribution by Passenger Class (Outlier Check)")
plt.tight_layout()
plt.savefig("viz5_fare_boxplot.png", dpi=150)
plt.close()

print("\nAll visualizations saved.")

# Save key figures for documentation
with open("key_figures.txt", "w") as f:
    f.write(f"raw_shape={df_raw.shape}\n")
    f.write(f"clean_shape={df.shape}\n")
    f.write(f"duplicates_removed={n_dupes}\n")
    f.write(f"median_age={median_age}\n")
    f.write(f"mode_embarked={mode_embarked}\n")
    f.write(f"survival_rate_overall={survival_rate_overall:.3f}\n")
    f.write(f"survival_female={survival_by_sex.get('female'):.3f}\n")
    f.write(f"survival_male={survival_by_sex.get('male'):.3f}\n")
    for cls in [1, 2, 3]:
        f.write(f"survival_class_{cls}={survival_by_class.get(cls):.3f}\n")
    f.write(f"corr_age_fare={corr_numeric.loc['Age','Fare']:.3f}\n")
    f.write(f"corr_fare_familysize={corr_numeric.loc['Fare','FamilySize']:.3f}\n")
