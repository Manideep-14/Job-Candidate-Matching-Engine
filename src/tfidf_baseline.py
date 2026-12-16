
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RANDOM_STATE = 42

print("Loading training and evaluation datasets...")

train = pd.read_csv("data/processed/pairs/train_pairs.csv")
validation = pd.read_csv("data/processed/pairs/validation_pairs.csv")
test = pd.read_csv("data/processed/pairs/test_pairs.csv")

# Fit TF-IDF vocabulary using training data only
training_documents = pd.concat([
    train["job_description"].fillna(""),
    train["resume_text"].fillna("")
]).tolist()

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

vectorizer.fit(training_documents)

print("Vocabulary size:", len(vectorizer.vocabulary_))

def calculate_scores(data):
    job_vectors = vectorizer.transform(
        data["job_description"].fillna("").astype(str)
    )

    resume_vectors = vectorizer.transform(
        data["resume_text"].fillna("").astype(str)
    )

    # Calculate cosine similarity for each JD-CV pair
    scores = resume_vectors.multiply(job_vectors).sum(axis=1)
    return scores.A1

print("\nCalculating TF-IDF similarity...")

for name, data in [
    ("validation", validation),
    ("test", test)
]:
    data["tfidf_score"] = calculate_scores(data)

    output_path = Path(f"results/{name}_tfidf_scores.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(output_path, index=False)

    positive_mean = data.loc[
        data["label"] == 1, "tfidf_score"
    ].mean()

    negative_mean = data.loc[
        data["label"] == 0, "tfidf_score"
    ].mean()

    print(f"\n{name.upper()} RESULTS")
    print("Total pairs:", len(data))
    print("Average similarity:", round(data["tfidf_score"].mean(), 4))
    print("Positive-label average:", round(positive_mean, 4))
    print("Negative-label average:", round(negative_mean, 4))
    print("Saved:", output_path)

print("\nTF-IDF baseline completed successfully.")
print("Random seed:", RANDOM_STATE)
