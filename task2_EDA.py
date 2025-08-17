import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
df = pd.read_csv("books_data.csv")
print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:\n", df.head())

# 2. Basic Info
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

# 3. Descriptive Statistics
print("\nSummary Statistics:\n", df.describe(include="all"))

# --- FIX PRICE COLUMN ---
if "Price" in df.columns:
    df["Price"] = df["Price"].replace('[£]', '', regex=True)   # remove £ symbol
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce") # convert to float

# --- FIX RATING COLUMN (if it's object) ---
if "Rating" in df.columns and df["Rating"].dtype == "object":
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

# 4. Correlation Heatmap
print("\nCorrelation Heatmap")
num_df = df.select_dtypes(include=np.number)   # only numeric columns
print("Numeric columns for correlation:", num_df.columns.tolist())

if not num_df.empty:
    plt.figure(figsize=(8,6))
    sns.heatmap(num_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()
else:
    print(" No numeric columns available for correlation heatmap.")

print("\nEDA Completed. Insights printed above.")