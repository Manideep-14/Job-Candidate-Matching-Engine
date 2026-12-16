
import pandas as pd
import numpy as np
import re
from pathlib import Path
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

RANDOM_STATE = 42

print("Loading datasets...", flush=True)

train = pd.read_csv("data/processed/pairs/train_pairs.csv")
validation = pd.read_csv("data/processed/pairs/validation_pairs.csv")
test = pd.read_csv("data/processed/pairs/test_pairs.csv")


# --------------------------------------------------
# 1. TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    return re.findall(
        r"c\+\+|c#|\.net|[a-z][a-z0-9]*",
        str(text).lower()
    )


# --------------------------------------------------
# 2. WORD2VEC TRAINING CORPUS
# --------------------------------------------------

# Use unique training resumes only
training_corpus = [
    tokenize(text)
    for text in train["resume_text"].dropna().unique()
]

# Remove empty token lists
training_corpus = [
    tokens for tokens in training_corpus if tokens
]

print(
    "Training CV documents:",
    len(training_corpus),
    flush=True
)


# --------------------------------------------------
# 3. TF-IDF FITTING ON TRAINING DATA ONLY
# --------------------------------------------------

tfidf_documents = pd.concat([
    train["resume_text"].fillna(""),
    train["job_description"].fillna("")
]).tolist()

tfidf = TfidfVectorizer(
    tokenizer=tokenize,
    token_pattern=None,
    lowercase=False,
    ngram_range=(1, 1),
    min_df=2,
    max_features=20000
)

tfidf.fit(tfidf_documents)

vocabulary = tfidf.vocabulary_

print(
    "TF-IDF vocabulary size:",
    len(vocabulary),
    flush=True
)


# --------------------------------------------------
# 4. EMBEDDING GENERATION
# --------------------------------------------------

def make_embedding(text, model, pooling):

    tokens = tokenize(text)

    # Ignore OOV tokens
    known_tokens = [
        token for token in tokens
        if token in model.wv
    ]

    # Handle documents with no known words
    if not known_tokens:
        return np.zeros(model.vector_size)

    vectors = np.array([
        model.wv[token]
        for token in known_tokens
    ])

    # Mean pooling
    if pooling == "mean":
        return vectors.mean(axis=0)

    # TF-IDF weighted pooling
    row = tfidf.transform([str(text)])

    weights = []

    for token in known_tokens:

        feature_index = vocabulary.get(token)

        if feature_index is None:
            weights.append(0.0)
        else:
            weights.append(
                float(row[0, feature_index])
            )

    weights = np.array(weights, dtype=float)

    # Fallback if all weights are zero
    if weights.sum() == 0:
        weights = np.ones(len(known_tokens))

    return np.average(
        vectors,
        axis=0,
        weights=weights
    )


# --------------------------------------------------
# 5. COSINE SIMILARITY
# --------------------------------------------------

def cosine_score(a, b):

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


# --------------------------------------------------
# 6. WORD2VEC CONFIGURATIONS
# --------------------------------------------------

results = []

configurations = [
    (100, 5, 0),
    (100, 10, 0),
    (200, 5, 0),
    (200, 10, 0),
    (100, 5, 1),
    (100, 10, 1),
    (200, 5, 1),
    (200, 10, 1)
]


# --------------------------------------------------
# 7. PREPARE EVALUATION TEXTS
# --------------------------------------------------

all_texts = set()

for data in [validation, test]:

    all_texts.update(
        data["job_description"].dropna().astype(str)
    )

    all_texts.update(
        data["resume_text"].dropna().astype(str)
    )


# --------------------------------------------------
# 8. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

for dimensions, window, sg in configurations:

    architecture = (
        "Skip-gram" if sg == 1 else "CBOW"
    )

    print(
        f"\nTraining {architecture}: "
        f"dimensions={dimensions}, window={window}",
        flush=True
    )

    # Create model
    model = Word2Vec(
        vector_size=dimensions,
        window=window,
        min_count=2,
        workers=1,
        sg=sg,
        seed=RANDOM_STATE,
        epochs=10
    )

    # Build vocabulary
    model.build_vocab(training_corpus)

    # Train model
    model.train(
        training_corpus,
        total_examples=model.corpus_count,
        epochs=model.epochs,
        compute_loss=True
    )

    # Validate vectors
    vectors = model.wv.vectors

    print(
        "All vectors finite:",
        np.isfinite(vectors).all(),
        flush=True
    )

    print(
        "Vector shape:",
        vectors.shape,
        flush=True
    )

    print(
        "Word2Vec vocabulary size:",
        len(model.wv),
        flush=True
    )

    # Nearest-neighbour sanity check
    if "data" in model.wv:

        print(
            "Nearest words to data:",
            model.wv.most_similar("data", topn=5),
            flush=True
        )

    else:

        print("'data' is not in the vocabulary.")

    # Evaluate both pooling methods
    for pooling in ["mean", "tfidf_weighted"]:

        print(
            f"Evaluating {pooling} pooling...",
            flush=True
        )

        # Cache embeddings
        embedding_cache = {
            text: make_embedding(
                text,
                model,
                pooling
            )
            for text in all_texts
        }

        for split_name, data in [
            ("validation", validation),
            ("test", test)
        ]:

            scores = []

            for _, row in data.iterrows():

                job_vector = embedding_cache[
                    str(row["job_description"])
                ]

                resume_vector = embedding_cache[
                    str(row["resume_text"])
                ]

                scores.append(
                    cosine_score(
                        job_vector,
                        resume_vector
                    )
                )

            scores = np.array(scores)

            labels = data["label"].to_numpy()

            positive = scores[labels == 1]
            negative = scores[labels == 0]

            results.append({

                "architecture": architecture,
                "dimensions": dimensions,
                "window": window,
                "pooling": pooling,
                "split": split_name,

                "average_similarity": float(
                    np.mean(scores)
                ),

                "positive_similarity": float(
                    np.mean(positive)
                ),

                "negative_similarity": float(
                    np.mean(negative)
                )
            })

            if split_name == "test":

                print(
                    f"{pooling}: "
                    f"positive={np.mean(positive):.4f}, "
                    f"negative={np.mean(negative):.4f}",
                    flush=True
                )


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = Path(
    "results/word2vec_comparison.csv"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    output_path,
    index=False
)


# --------------------------------------------------
# 10. SUMMARY
# --------------------------------------------------

print("\n========== WORD2VEC SUMMARY ==========")

print(
    "Configurations:",
    len(configurations)
)

print(
    "Evaluation records:",
    len(results_df)
)

print(
    "Saved:",
    output_path
)

print(
    "\nWord2Vec experiments completed successfully."
)
