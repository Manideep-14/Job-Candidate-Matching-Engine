
import pandas as pd
import numpy as np
import re
from pathlib import Path
from gensim.models import Word2Vec

RANDOM_STATE = 42

print("Loading datasets...", flush=True)

train = pd.read_csv("data/processed/pairs/train_pairs.csv")
test = pd.read_csv("data/processed/pairs/test_pairs.csv")
jobs = pd.read_csv("data/raw/job_descriptions.csv")
lexicon = pd.read_csv("data/raw/skill_lexicon.csv")

tfidf_results = pd.read_csv("results/test_tfidf_scores.csv")

test = test.merge(
    tfidf_results[["job_id", "candidate_id", "tfidf_score"]],
    on=["job_id", "candidate_id"],
    how="left"
)

test["tfidf_score"] = test["tfidf_score"].fillna(0)


# --------------------------------------------------
# 1. TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    return re.findall(
        r"c\+\+|c#|\.net|[a-z][a-z0-9]*",
        str(text).lower()
    )


# --------------------------------------------------
# 2. TRAIN WORD2VEC ON TRAINING RESUMES ONLY
# --------------------------------------------------

print("\nTraining Word2Vec model...", flush=True)

training_corpus = [
    tokenize(text)
    for text in train["resume_text"].dropna().unique()
]

training_corpus = [
    tokens for tokens in training_corpus if tokens
]

w2v_model = Word2Vec(
    vector_size=100,
    window=5,
    min_count=2,
    workers=1,
    sg=1,
    seed=RANDOM_STATE,
    epochs=10
)

w2v_model.build_vocab(training_corpus)

w2v_model.train(
    training_corpus,
    total_examples=w2v_model.corpus_count,
    epochs=w2v_model.epochs
)

print("Word2Vec training completed.", flush=True)
print("Vocabulary:", len(w2v_model.wv))


# --------------------------------------------------
# 3. WORD2VEC EMBEDDINGS
# --------------------------------------------------

def make_embedding(text):

    tokens = [
        token for token in tokenize(text)
        if token in w2v_model.wv
    ]

    if not tokens:
        return np.zeros(100)

    vectors = np.array([
        w2v_model.wv[token] for token in tokens
    ])

    return vectors.mean(axis=0)


def cosine_score(a, b):

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


print("Calculating Word2Vec similarities...", flush=True)

embedding_cache = {}

def cached_embedding(text):
    text = str(text)

    if text not in embedding_cache:
        embedding_cache[text] = make_embedding(text)

    return embedding_cache[text]


word2vec_scores = []

for _, row in test.iterrows():

    job_vector = cached_embedding(row["job_description"])
    resume_vector = cached_embedding(row["resume_text"])

    word2vec_scores.append(
        cosine_score(job_vector, resume_vector)
    )

test["word2vec_score"] = word2vec_scores


# --------------------------------------------------
# 4. SKILL MATCHING
# --------------------------------------------------

def normalise(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9+#. ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


skill_dictionary = {}

for _, row in lexicon.iterrows():

    canonical = normalise(row["canonical_skill"])

    aliases = str(row["aliases"]).split(";")
    aliases.append(str(row["canonical_skill"]))

    skill_dictionary[canonical] = [
        normalise(alias)
        for alias in aliases
        if normalise(alias)
    ]


def extract_required_skills(required_skills):

    found = []

    for canonical, aliases in skill_dictionary.items():

        for alias in aliases:

            if alias and re.search(
                r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])",
                normalise(required_skills)
            ):
                found.append(canonical)
                break

    return list(set(found))


def calculate_skill_score(resume_text, required_skills):

    resume = " " + normalise(resume_text) + " "

    if not required_skills:
        return 0.0

    matched = 0

    for skill in required_skills:

        aliases = skill_dictionary.get(skill, [skill])

        found = any(
            re.search(
                r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])",
                resume
            )
            for alias in aliases
        )

        if found:
            matched += 1

    return matched / len(required_skills)


print("Calculating skill matching scores...", flush=True)

job_skill_map = {}

for _, job in jobs.iterrows():
    job_skill_map[job["job_id"]] = extract_required_skills(
        job["required_skills"]
    )

test["skill_score"] = [
    calculate_skill_score(
        row["resume_text"],
        job_skill_map.get(row["job_id"], [])
    )
    for _, row in test.iterrows()
]


# --------------------------------------------------
# 5. RANKING METRICS
# --------------------------------------------------

def precision_at_k(labels, k):
    return float(np.mean(labels[:k])) if len(labels[:k]) else 0.0


def recall_at_k(labels, total_relevant, k):

    if total_relevant == 0:
        return 0.0

    return float(sum(labels[:k]) / total_relevant)


def average_precision(labels):

    labels = np.array(labels)

    relevant_positions = np.where(labels == 1)[0]

    if len(relevant_positions) == 0:
        return 0.0

    precisions = [
        np.sum(labels[:position + 1]) / (position + 1)
        for position in relevant_positions
    ]

    return float(np.mean(precisions))


def ndcg_at_k(labels, k=10):

    labels = np.array(labels, dtype=float)

    actual = labels[:k]

    if len(actual) == 0:
        return 0.0

    discounts = np.log2(np.arange(2, len(actual) + 2))

    dcg = np.sum((2 ** actual - 1) / discounts)

    ideal = np.sort(labels)[::-1][:k]

    ideal_dcg = np.sum(
        (2 ** ideal - 1) / discounts
    )

    return float(dcg / ideal_dcg) if ideal_dcg > 0 else 0.0


def reciprocal_rank(labels):

    for index, label in enumerate(labels):

        if label == 1:
            return 1.0 / (index + 1)

    return 0.0


# --------------------------------------------------
# 6. RANKING CONFIGURATIONS
# --------------------------------------------------

test["semantic_only"] = test["tfidf_score"]
test["word2vec_only"] = test["word2vec_score"]
test["skill_only"] = test["skill_score"]


def min_max_normalise(scores):

    minimum = scores.min()
    maximum = scores.max()

    if maximum == minimum:
        return pd.Series(0.0, index=scores.index)

    return (scores - minimum) / (maximum - minimum)


test["semantic_normalised"] = (
    test.groupby("job_id")["tfidf_score"]
    .transform(min_max_normalise)
)

test["combined_score"] = (
    0.5 * test["semantic_normalised"]
    + 0.5 * test["skill_score"]
)


configurations = [
    "semantic_only",
    "word2vec_only",
    "skill_only",
    "combined_score"
]


# --------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------

all_metrics = []
ranked_outputs = []

print("\n========== RANKING EVALUATION ==========")

for configuration in configurations:

    print(f"\nEvaluating: {configuration}")

    for job_id, group in test.groupby("job_id"):

        ranked = group.sort_values(
            configuration,
            ascending=False
        ).copy()

        labels = ranked["label"].astype(int).tolist()

        total_relevant = int(sum(labels))

        metrics = {
            "configuration": configuration,
            "job_id": job_id,
            "Precision@5": precision_at_k(labels, 5),
            "Precision@10": precision_at_k(labels, 10),
            "Recall@10": recall_at_k(labels, total_relevant, 10),
            "MAP": average_precision(labels),
            "NDCG@10": ndcg_at_k(labels, 10),
            "MRR": reciprocal_rank(labels)
        }

        all_metrics.append(metrics)

        ranked["configuration"] = configuration
        ranked["rank"] = range(1, len(ranked) + 1)

        ranked_outputs.append(ranked)

        print(
            f"{job_id}: "
            f"P@10={metrics['Precision@10']:.4f}, "
            f"Recall@10={metrics['Recall@10']:.4f}, "
            f"NDCG@10={metrics['NDCG@10']:.4f}"
        )


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

output_dir = Path("results")
output_dir.mkdir(parents=True, exist_ok=True)

metrics_df = pd.DataFrame(all_metrics)
ranked_df = pd.concat(ranked_outputs, ignore_index=True)

metrics_df.to_csv(
    output_dir / "ranking_metrics_by_job.csv",
    index=False
)

ranked_df.to_csv(
    output_dir / "ranked_candidates.csv",
    index=False
)

summary = (
    metrics_df.groupby("configuration")
    .mean(numeric_only=True)
)

summary.to_csv(
    output_dir / "ranking_summary.csv"
)


# --------------------------------------------------
# 9. SUMMARY
# --------------------------------------------------

print("\n========== OVERALL RANKING SUMMARY ==========")
print(summary.round(4).to_string())

print("\nSaved:")
print("results/ranking_metrics_by_job.csv")
print("results/ranked_candidates.csv")
print("results/ranking_summary.csv")

print("\nRanking evaluation completed.")
