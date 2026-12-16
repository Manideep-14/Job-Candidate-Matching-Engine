
import pandas as pd
from pathlib import Path

print("Loading job descriptions...")

jobs = pd.read_csv("data/raw/job_descriptions.csv")

# Input datasets created in the previous split step
split_files = {
    "train": "data/processed/train.csv",
    "validation": "data/processed/validation.csv",
    "test": "data/processed/test.csv"
}

output_dir = Path("data/processed/pairs")
output_dir.mkdir(parents=True, exist_ok=True)

for split_name, file_path in split_files.items():

    print(f"\nCreating {split_name} pairs...")

    resumes = pd.read_csv(file_path)

    pairs = []

    for _, job in jobs.iterrows():

        for _, resume in resumes.iterrows():

            # Weak supervision: matching categories receive label 1
            label = int(resume["Category"] == job["category"])

            pairs.append({
                "job_id": job["job_id"],
                "job_title": job["job_title"],
                "job_description": job["job_description"],
                "required_skills": job["required_skills"],
                "candidate_id": resume["ID"],
                "candidate_category": resume["Category"],
                "resume_text": resume["processed_text"],
                "label": label
            })

    pairs_df = pd.DataFrame(pairs)

    # Save each split separately
    output_path = output_dir / f"{split_name}_pairs.csv"
    pairs_df.to_csv(output_path, index=False)

    print("Total pairs:", len(pairs_df))
    print("Relevant pairs:", int(pairs_df["label"].sum()))
    print("Non-relevant pairs:", int((pairs_df["label"] == 0).sum()))
    print("Saved:", output_path)

    # Verify candidate IDs remain within their original split
    assert set(pairs_df["candidate_id"]).issubset(set(resumes["ID"]))

print("\nAll JD-CV pairs created successfully.")
print("Label assumption: 1 = matching category, 0 = different category.")
