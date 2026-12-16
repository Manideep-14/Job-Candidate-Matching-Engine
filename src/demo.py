
import numpy as np
import re
from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RESUME_FILE = ROOT / "data" / "processed" / "cleaned_resumes.csv"
JOBS_FILE = ROOT / "data" / "raw" / "job_descriptions.csv"
SKILLS_FILE = ROOT / "data" / "raw" / "skill_lexicon.csv"
FEEDBACK_FILE = ROOT / "data" / "raw" / "feedback.csv"
TRAIN_PAIRS_FILE = ROOT / "data" / "processed" / "pairs" / "train_pairs.csv"


# ==========================================
# LOAD DATASETS
# ==========================================

def load_data():

    resumes = pd.read_csv(RESUME_FILE).fillna("")
    jobs = pd.read_csv(JOBS_FILE).fillna("")
    skills = pd.read_csv(SKILLS_FILE).fillna("")
    feedback = pd.read_csv(FEEDBACK_FILE).fillna("")

    return resumes, jobs, skills, feedback


# ==========================================
# SKILL LEXICON
# ==========================================

def get_skill_aliases(skill_df):

    aliases = {}

    for _, row in skill_df.iterrows():

        canonical = str(row["canonical_skill"]).strip()

        aliases[canonical] = [canonical]

        raw_aliases = str(row["aliases"]).strip()

        if raw_aliases and raw_aliases.lower() != "nan":

            aliases[canonical].extend(
                [x.strip() for x in raw_aliases.split("|") if x.strip()]
            )

    return aliases


# ==========================================
# SKILL EXTRACTION
# ==========================================

def extract_skills(text, skill_aliases):

    text = str(text).lower()

    found = set()

    for canonical, variations in skill_aliases.items():

        for variation in variations:

            pattern = (
                r"(?<!\w)"
                + re.escape(variation.lower())
                + r"(?!\w)"
            )

            if re.search(pattern, text):

                found.add(canonical)
                break

    return found


# ==========================================
# SKILL MATCHING SCORE
# ==========================================

def calculate_skill_scores(job_text, resume_texts, skill_aliases):

    job_skills = extract_skills(job_text, skill_aliases)

    scores = []

    for resume_text in resume_texts:

        candidate_skills = extract_skills(
            resume_text,
            skill_aliases
        )

        if job_skills:

            score = (
                len(job_skills & candidate_skills)
                / len(job_skills)
            )

        else:

            score = 0.0

        scores.append(score)

    return np.array(scores, dtype=float), job_skills


# ==========================================
# SENTIMENT MODEL TRAINING
# ==========================================

def train_sentiment_model(feedback):

    texts = feedback["feedback_text"].astype(str)

    labels = (
        feedback["sentiment"]
        .astype(str)
        .str.lower()
    )

    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    X = vectorizer.fit_transform(texts)

    base_model = LinearSVC(
        class_weight="balanced",
        random_state=42
    )

    model = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=3
    )

    model.fit(X, labels)

    return vectorizer, model


# ==========================================
# CANDIDATE SUITABILITY CLASSIFIER
# ==========================================

def train_suitability_model():

    train_pairs = pd.read_csv(TRAIN_PAIRS_FILE).fillna("")

    training_texts = (
        train_pairs["job_description"].astype(str)
        + " "
        + train_pairs["required_skills"].astype(str)
        + " "
        + train_pairs["resume_text"].astype(str)
    )

    labels = train_pairs["label"].astype(int)

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )

    X = vectorizer.fit_transform(training_texts)

    base_model = LinearSVC(
        class_weight="balanced",
        random_state=42
    )

    model = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=3
    )

    model.fit(X, labels)

    return vectorizer, model


# ==========================================
# CANDIDATE RANKING ENGINE
# ==========================================

def rank_candidates(job_text, resumes, skill_aliases):

    resume_texts = (
        resumes["Resume_str"]
        .astype(str)
        .tolist()
    )

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )

    all_texts = [job_text] + resume_texts

    matrix = vectorizer.fit_transform(all_texts)

    semantic_scores = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    ).flatten()

    skill_scores, job_skills = calculate_skill_scores(
        job_text,
        resume_texts,
        skill_aliases
    )

    # Min-max normalisation

    minimum = semantic_scores.min()
    maximum = semantic_scores.max()

    if maximum > minimum:

        semantic_normalized = (
            (semantic_scores - minimum)
            / (maximum - minimum)
        )

    else:

        semantic_normalized = semantic_scores

    # Combined ranking score

    combined_scores = (
        0.5 * semantic_normalized
        + 0.5 * skill_scores
    )

    results = pd.DataFrame({

        "candidate_id": resumes["ID"],

        "category": resumes["Category"],

        "semantic_score": semantic_scores,

        "skill_score": skill_scores,

        "combined_score": combined_scores

    })

    results = results.sort_values(
        "combined_score",
        ascending=False
    ).reset_index(drop=True)

    return results, job_skills


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    print("\n====================================")
    print(" JOB-CANDIDATE MATCHING ENGINE")
    print("====================================")

    # Load datasets

    resumes, jobs, skills, feedback = load_data()

    skill_aliases = get_skill_aliases(skills)

    print(f"\nLoaded candidates: {len(resumes)}")

    print(f"Available jobs: {len(jobs)}")

    # Display jobs

    print("\nAvailable job descriptions:")

    for _, row in jobs.iterrows():

        print(
            f"{row['job_id']} - {row['job_title']}"
        )

    # Get job ID

    job_id = input(
        "\nEnter Job ID (example: JD01): "
    ).strip()

    selected = jobs[
        jobs["job_id"].astype(str) == job_id
    ]

    if selected.empty:

        print("Invalid Job ID. Please run the program again.")
        return

    job = selected.iloc[0]

    job_text = (
        str(job["job_description"])
        + " "
        + str(job["required_skills"])
    )

    print(f"\nSelected role: {job['job_title']}")

    print("Ranking candidates...")

    # Rank candidates

    results, job_skills = rank_candidates(
        job_text,
        resumes,
        skill_aliases
    )

    # Calculate candidate suitability probabilities

    print("\nTraining candidate suitability classifier...")

    suitability_vectorizer, suitability_model = train_suitability_model()

    resume_lookup = resumes.set_index("ID")["Resume_str"]

    candidate_resume_texts = (
        results["candidate_id"]
        .map(resume_lookup)
        .fillna("")
        .astype(str)
    )

    suitability_texts = (
        str(job["job_description"])
        + " "
        + str(job["required_skills"])
        + " "
        + candidate_resume_texts
    )

    suitability_features = suitability_vectorizer.transform(
        suitability_texts
    )

    suitability_probabilities = suitability_model.predict_proba(
        suitability_features
    )

    positive_index = list(suitability_model.classes_).index(1)

    results["suitability_probability"] = (
        suitability_probabilities[:, positive_index]
    )

    # Display extracted skills

    print("\nSkills identified in the job description:")

    if job_skills:

        print(", ".join(sorted(job_skills)))

    else:

        print("No skills detected")

    # Display top 10

    print("\n========== TOP 10 CANDIDATES ==========")

    display = results.head(10).copy()

    for column in [
        "semantic_score",
        "skill_score",
        "combined_score",
        "suitability_probability"
    ]:

        display[column] = (
            display[column] * 100
        ).round(2)

    print(display.to_string(index=False))

    # Save ranking

    output_file = (
        ROOT
        / "results"
        / "demo_ranked_candidates.csv"
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nFull ranking saved to: {output_file}"
    )

    # ======================================
    # SENTIMENT CLASSIFICATION
    # ======================================

    print("\n========== FEEDBACK SENTIMENT ==========")

    feedback_text = input(
        "Enter candidate feedback to classify "
        "(or press Enter to skip): "
    ).strip()

    if feedback_text:

        sentiment_vectorizer, sentiment_model = (
            train_sentiment_model(feedback)
        )

        feedback_features = (
            sentiment_vectorizer.transform(
                [feedback_text]
            )
        )

        prediction = sentiment_model.predict(
            feedback_features
        )[0]

        probabilities = (
            sentiment_model.predict_proba(
                feedback_features
            )[0]
        )

        class_names = list(
            sentiment_model.classes_
        )

        positive_index = class_names.index(
            "positive"
        )

        negative_index = class_names.index(
            "negative"
        )

        positive_probability = (
            probabilities[positive_index]
        )

        negative_probability = (
            probabilities[negative_index]
        )

        print(
            f"\nPredicted sentiment: {prediction.upper()}"
        )

        print(
            f"Positive probability: "
            f"{positive_probability:.4f}"
        )

        print(
            f"Negative probability: "
            f"{negative_probability:.4f}"
        )

        print(
            "\nNote: These are sigmoid-calibrated "
            "estimates, not guaranteed probabilities."
        )

    else:

        print("Feedback classification skipped.")

    print("\nDemo completed successfully.")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
