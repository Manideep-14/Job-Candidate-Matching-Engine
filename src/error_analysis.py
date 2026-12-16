
import pandas as pd
from pathlib import Path

print("Loading ranked candidates and job descriptions...")

ranked = pd.read_csv("results/ranked_candidates.csv")
jobs = pd.read_csv("data/raw/job_descriptions.csv")

# Select two job descriptions for error analysis
selected_jobs = ["JD01", "JD08"]

# Analyse the combined ranking
combined = ranked[
    (ranked["configuration"] == "combined_score") &
    (ranked["job_id"].isin(selected_jobs))
].copy()

print("\n========== TOP-10 ERROR ANALYSIS ==========")

error_results = []

for job_id in selected_jobs:

    job_info = jobs[jobs["job_id"] == job_id].iloc[0]

    print("\n----------------------------------------")
    print("Job ID:", job_id)
    print("Job Title:", job_info["job_title"])
    print("----------------------------------------")

    job_candidates = combined[
        combined["job_id"] == job_id
    ].sort_values("rank")

    top_10 = job_candidates.head(10).copy()

    relevant = int((top_10["label"] == 1).sum())
    irrelevant = int((top_10["label"] == 0).sum())

    print("\nTop 10 candidates:")

    for _, row in top_10.iterrows():

        status = (
            "Relevant"
            if row["label"] == 1
            else "Not Relevant"
        )

        print(
            f"Rank: {int(row['rank'])} | "
            f"Candidate ID: {row['candidate_id']} | "
            f"Status: {status} | "
            f"Semantic Score: {row['tfidf_score']:.4f} | "
            f"Skill Score: {row['skill_score']:.4f} | "
            f"Combined Score: {row['combined_score']:.4f}"
        )

        error_results.append({
            "job_id": job_id,
            "job_title": job_info["job_title"],
            "rank": int(row["rank"]),
            "candidate_id": row["candidate_id"],
            "actual_label": int(row["label"]),
            "prediction": status,
            "tfidf_score": row["tfidf_score"],
            "skill_score": row["skill_score"],
            "combined_score": row["combined_score"]
        })

    print("\nError summary:")
    print("Relevant candidates:", relevant)
    print("Irrelevant candidates:", irrelevant)
    print("Precision@10:", round(relevant / 10, 4))

    if irrelevant > 0:
        print(
            "False positives:",
            irrelevant,
            "- candidates ranked in the top 10 "
            "but labelled non-relevant."
        )

    if relevant < 10:
        print(
            "Top-10 misses:",
            10 - relevant,
            "- the remaining top-10 positions "
            "are occupied by non-relevant candidates."
        )

# Save the analysis
output = pd.DataFrame(error_results)

Path("results").mkdir(exist_ok=True)

output.to_csv(
    "results/top10_error_analysis.csv",
    index=False
)

print("\nAnalysis saved to:")
print("results/top10_error_analysis.csv")

print("\nTop-10 error analysis completed.")
