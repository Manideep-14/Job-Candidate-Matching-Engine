
import pandas as pd
import re
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

# Load manually labelled skill pairs
df = pd.read_csv("data/raw/skill_pairs_labeled.csv")

def normalise(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9+#. ]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

# Method 1: Character trigram Jaccard similarity
def get_trigrams(text):
    text = normalise(text)
    text = "  " + text + "  "
    return {
        text[i:i+3]
        for i in range(len(text)-2)
    }

def jaccard_similarity(a, b):
    set_a = get_trigrams(a)
    set_b = get_trigrams(b)

    union = set_a | set_b

    if not union:
        return 0.0

    return len(set_a & set_b) / len(union)

# Method 2: Levenshtein edit distance
def levenshtein_distance(a, b):
    a = normalise(a)
    b = normalise(b)

    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, start=1):
        current = [i]

        for j, char_b in enumerate(b, start=1):
            insert_cost = current[j-1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j-1] + (char_a != char_b)

            current.append(min(
                insert_cost,
                delete_cost,
                replace_cost
            ))

        previous = current

    return previous[-1]

def levenshtein_similarity(a, b):
    a = normalise(a)
    b = normalise(b)

    maximum_length = max(len(a), len(b))

    if maximum_length == 0:
        return 1.0

    distance = levenshtein_distance(a, b)

    return 1 - distance / maximum_length

# Calculate both similarity scores
df["jaccard_score"] = df.apply(
    lambda row: jaccard_similarity(
        row["skill1"], row["skill2"]
    ),
    axis=1
)

df["levenshtein_score"] = df.apply(
    lambda row: levenshtein_similarity(
        row["skill1"], row["skill2"]
    ),
    axis=1
)

# Initial threshold: 0.5
THRESHOLD = 0.5

df["jaccard_prediction"] = (
    df["jaccard_score"] >= THRESHOLD
).astype(int)

df["levenshtein_prediction"] = (
    df["levenshtein_score"] >= THRESHOLD
).astype(int)

# Evaluate both methods
def evaluate_method(actual, predicted, method_name):
    print(f"\n{method_name} RESULTS")
    print("Precision:", round(
        precision_score(actual, predicted, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(actual, predicted, zero_division=0), 4
    ))
    print("F1-score:", round(
        f1_score(actual, predicted, zero_division=0), 4
    ))

print("========== SKILL MATCHING EVALUATION ==========")

evaluate_method(
    df["label"],
    df["jaccard_prediction"],
    "Character Trigram Jaccard"
)

evaluate_method(
    df["label"],
    df["levenshtein_prediction"],
    "Levenshtein"
)

# Save detailed evaluation results
output_path = Path("results/skill_matching_results.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("\nTotal labelled pairs:", len(df))
print("Saved:", output_path)
print("\nSkill matching evaluation completed.")
