
import pandas as pd
import re
from pathlib import Path

# Load original dataset
df = pd.read_csv("data/raw/resumes.csv")

print("Starting dataset cleaning...")

# Keep only the columns required for our project
clean_df = df[["ID", "Category", "Resume_str"]].copy()

# Remove missing resume text
clean_df["Resume_str"] = clean_df["Resume_str"].fillna("").astype(str)

initial_count = len(clean_df)

# Patterns for removing personal contact information
email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
url_pattern = r"https?://\S+|www\.\S+"
phone_pattern = r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)"

def clean_resume(text):
    text = text.lower()

    # Remove email addresses and URLs
    text = re.sub(email_pattern, " ", text, flags=re.IGNORECASE)
    text = re.sub(url_pattern, " ", text, flags=re.IGNORECASE)

    # Remove likely phone numbers (at least 8 digits)
    def remove_phone(match):
        digits = re.sub(r"\D", "", match.group())
        return " " if len(digits) >= 8 else match.group()

    text = re.sub(phone_pattern, remove_phone, text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text

# Clean resume text
clean_df["Resume_str"] = clean_df["Resume_str"].apply(clean_resume)

# Remove empty resumes
clean_df = clean_df[clean_df["Resume_str"].str.strip() != ""]

after_empty_removal = len(clean_df)

# Remove duplicate resume texts
clean_df = clean_df.drop_duplicates(
    subset=["Resume_str"], keep="first"
)

final_count = len(clean_df)

# Save cleaned dataset
output_path = Path("data/processed/cleaned_resumes.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

clean_df.to_csv(output_path, index=False)

# Print summary only; do not print resume contents
print("\n========== CLEANING SUMMARY ==========")
print("Original resumes:", initial_count)
print("Removed empty resumes:", initial_count - after_empty_removal)
print("Removed duplicate resumes:", after_empty_removal - final_count)
print("Final cleaned resumes:", final_count)
print("Remaining columns:", list(clean_df.columns))
print("\nCleaned dataset saved to:", output_path)
print("Resume text was not printed.")
