import pandas as pd
import re
from pathlib import Path

print("Loading processed resumes and skill lexicon...")

df = pd.read_csv("data/processed/preprocessed_resumes.csv")
lexicon = pd.read_csv("data/raw/skill_lexicon.csv")

# Extract canonical skills using the existing aliases
skill_patterns = []

for _, row in lexicon.iterrows():
    canonical = row["canonical_skill"]
    aliases = str(row["aliases"]).split(";")

    for alias in [canonical] + aliases:
        alias = alias.strip()
        if alias:
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(alias) + r"(?![a-zA-Z0-9])"
            skill_patterns.append((canonical, re.compile(pattern, re.IGNORECASE)))

def extract_skills(text):
    text = str(text)
    found = set()

    for canonical, pattern in skill_patterns:
        if pattern.search(text):
            found.add(canonical)

    return "; ".join(sorted(found))

# Heuristic extraction from flattened resume text
section_markers = (
    r"\b(?:education|educational background|academic background|"
    r"skills|technical skills|key skills|"
    r"experience|work experience|professional experience|employment history|"
    r"certifications|certification|projects|accomplishments|summary|objective)\b"
)

def extract_section(text, section_pattern):
    text = str(text)
    match = re.search(section_pattern, text, re.IGNORECASE)

    if not match:
        return ""

    start = match.end()
    remaining = text[start:]

    next_section = re.search(section_markers, remaining, re.IGNORECASE)

    if next_section:
        remaining = remaining[:next_section.start()]

    return remaining.strip(" :-,.;")

# Extract skills from original resume text
df["extracted_skills"] = df["Resume_str"].fillna("").apply(extract_skills)

# Extract likely experience and education text
df["experience_text"] = df["Resume_str"].fillna("").apply(
    lambda text: extract_section(
        text,
        r"\b(?:work experience|professional experience|employment history|experience)\b"
    )
)

df["education_text"] = df["Resume_str"].fillna("").apply(
    lambda text: extract_section(
        text,
        r"\b(?:educational background|academic background|education)\b"
    )
)

# Save separate output without overwriting existing files
output = Path("data/processed/resumes_with_extracted_sections.csv")
df.to_csv(output, index=False)

print("\n========== EXTRACTION SUMMARY ==========")
print("Total resumes:", len(df))
print("Resumes with extracted skills:", (df["extracted_skills"] != "").sum())
print("Resumes with experience text:", (df["experience_text"] != "").sum())
print("Resumes with education text:", (df["education_text"] != "").sum())
print("Output:", output)
print("\nNote: Experience and education extraction is heuristic.")
print("Review sample records before treating extracted sections as accurate.")
