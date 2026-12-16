
import pandas as pd

df = pd.read_csv("results/skill_matching_results.csv")

methods = {
    "Jaccard": "jaccard_prediction",
    "Levenshtein": "levenshtein_prediction"
}

for method, prediction_column in methods.items():

    print(f"\n========== {method.upper()} ERROR ANALYSIS ==========")

    false_positives = df[
        (df["label"] == 0) &
        (df[prediction_column] == 1)
    ]

    false_negatives = df[
        (df["label"] == 1) &
        (df[prediction_column] == 0)
    ]

    print("\nFalse positives:", len(false_positives))

    if not false_positives.empty:
        print(false_positives[
            ["skill1", "skill2", prediction_column]
        ].head(10).to_string(index=False))

    print("\nFalse negatives:", len(false_negatives))

    if not false_negatives.empty:
        print(false_negatives[
            ["skill1", "skill2", prediction_column]
        ].head(10).to_string(index=False))

print("\nError analysis completed.")
