
import pandas as pd
import re
from pathlib import Path

# Load original dataset
df = pd.read_csv("data/raw/resumes.csv")

# Work on a copy
audit = df[["ID", "Category", "Resume_str"]].copy()

# Convert missing text to empty strings
text = audit["Resume_str"].fillna("").astype(str)

# Patterns for possible personal information
email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"

phone_pattern = (
    r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"
)

url_pattern = r"https?://\S+|www\.\S+"

# Detect possible personal information
audit["possible_email"] = text.str.contains(
    email_pattern, regex=True, case=False
)

audit["possible_phone"] = text.str.contains(
    phone_pattern, regex=True
)

audit["possible_url"] = text.str.contains(
    url_pattern, regex=True, case=False
)

# Detect empty and very short CVs
audit["empty_resume"] = text.str.strip().eq("")
audit["very_short_resume"] = text.str.len() < 200

# Detect exact duplicate resume text
normalised_text = (
    text.str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

audit["duplicate_resume"] = normalised_text.duplicated(
    keep=False
) & normalised_text.ne("")

# Print aggregate results only
print("========== PRIVACY AUDIT ==========")
print("Possible email records:", audit["possible_email"].sum())
print("Possible phone records:", audit["possible_phone"].sum())
print("Possible URL records:", audit["possible_url"].sum())

print("\n========== DATA QUALITY ==========")
print("Empty resumes:", audit["empty_resume"].sum())
print("Very short resumes:", audit["very_short_resume"].sum())
print("Duplicate resume texts:",
      audit["duplicate_resume"].sum())

# Save safe audit summary without CV text
Path("results").mkdir(exist_ok=True)

audit.drop(columns=["Resume_str"], errors="ignore").to_csv(
    "results/privacy_audit_flags.csv", index=False
)

print("\nAudit flags saved to results/privacy_audit_flags.csv")
print("No resume text was printed or exported.")
