
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

print("Loading preprocessed dataset...")

df = pd.read_csv("data/processed/preprocessed_resumes.csv")

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df["Category"]
)

# Second split: divide temporary data equally
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["Category"]
)

# Check that candidate IDs do not overlap
train_ids = set(train_df["ID"])
val_ids = set(val_df["ID"])
test_ids = set(test_df["ID"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

# Save the three datasets
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "validation.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

print("\n========== DATA SPLIT SUMMARY ==========")
print("Total candidates:", len(df))
print("Training candidates:", len(train_df))
print("Validation candidates:", len(val_df))
print("Testing candidates:", len(test_df))

print("\n========== CATEGORY DISTRIBUTION ==========")
print("Training categories:", train_df["Category"].nunique())
print("Validation categories:", val_df["Category"].nunique())
print("Testing categories:", test_df["Category"].nunique())

print("\nCandidate overlap check: PASSED")
print("Random seed:", RANDOM_STATE)
print("All split files saved successfully.")
