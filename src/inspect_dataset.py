
import pandas as pd
from pathlib import Path

# Fix the random seed for reproducibility
RANDOM_SEED = 42

# Dataset location
file_path = Path("data/raw/resumes.csv")

# Check whether the file exists
if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found: {file_path}")

# Load the original dataset
print("Loading dataset...")
df = pd.read_csv(file_path, encoding="utf-8")

print("\n========== DATASET OVERVIEW ==========")

# Basic information
print("Total resumes:", len(df))
print("Total columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

# Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Duplicate records
print("\n========== DUPLICATE CHECK ==========")
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate IDs:", df["ID"].duplicated().sum())

# Category information
print("\n========== CATEGORY DISTRIBUTION ==========")
print(df["Category"].value_counts().to_string())

print("\nNumber of unique categories:",
      df["Category"].nunique())

# Resume text statistics
print("\n========== RESUME TEXT STATISTICS ==========")
print("Empty resume texts:",
      df["Resume_str"].fillna("").str.strip().eq("").sum())

print("Average resume length:",
      round(df["Resume_str"].fillna("").str.len().mean(), 2))

# Preview
print("\n========== FIRST THREE RECORDS ==========")
print(df[["ID", "Category", "Resume_str"]].head(3).to_string())

print("\nDataset inspection completed.")
