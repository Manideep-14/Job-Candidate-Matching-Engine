
import time
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. REPRODUCIBILITY
# --------------------------------------------------

SEED = 42
np.random.seed(SEED)

print("Loading labelled JD-CV pairs...", flush=True)

train = pd.read_csv("data/processed/pairs/train_pairs.csv")
validation = pd.read_csv("data/processed/pairs/validation_pairs.csv")
test = pd.read_csv("data/processed/pairs/test_pairs.csv")


def combine_text(data):
    return (
        data["job_description"].fillna("").astype(str)
        + " "
        + data["resume_text"].fillna("").astype(str)
    )


X_train_text = combine_text(train)
X_val_text = combine_text(validation)
X_test_text = combine_text(test)

y_train = train["label"].to_numpy(dtype=int)
y_val = validation["label"].to_numpy(dtype=int)
y_test = test["label"].to_numpy(dtype=int)

print("Training pairs:", len(train))
print("Validation pairs:", len(validation))
print("Testing pairs:", len(test))


# --------------------------------------------------
# 2. TF-IDF FEATURE EXTRACTION
# --------------------------------------------------

print("\nCreating TF-IDF features...", flush=True)

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(X_train_text)
X_val = vectorizer.transform(X_val_text)
X_test = vectorizer.transform(X_test_text)

print("Feature count:", X_train.shape[1])


# --------------------------------------------------
# 3. CONVERT LABELS TO -1 AND +1
# --------------------------------------------------

y_train_svm = np.where(y_train == 1, 1, -1)
y_val_svm = np.where(y_val == 1, 1, -1)
y_test_svm = np.where(y_test == 1, 1, -1)


# --------------------------------------------------
# 4. BALANCED CLASS WEIGHTS
# --------------------------------------------------

positive_count = np.sum(y_train == 1)
negative_count = np.sum(y_train == 0)

class_weights = {
    1: len(y_train) / (2 * positive_count),
    -1: len(y_train) / (2 * negative_count)
}

print("\nClass weights:", class_weights)


# --------------------------------------------------
# 5. LINEAR SVM FROM SCRATCH
# --------------------------------------------------

class LinearSVM:

    def __init__(
        self,
        learning_rate=0.01,
        lambda_param=0.001,
        epochs=8,
        batch_size=1024,
        seed=42,
        regularization="l2"
    ):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.regularization = regularization
        self.batch_size = batch_size
        self.seed = seed

        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):

        number_of_samples, number_of_features = X.shape

        self.weights = np.zeros(number_of_features)
        self.bias = 0.0

        rng = np.random.default_rng(self.seed)

        sample_weights = np.array([
            class_weights[int(label)] for label in y
        ])

        for epoch in range(self.epochs):

            indices = rng.permutation(number_of_samples)

            total_loss = 0.0
            batches = 0

            for start in range(
                0, number_of_samples, self.batch_size
            ):

                batch_indices = indices[
                    start:start + self.batch_size
                ]

                X_batch = X[batch_indices]
                y_batch = y[batch_indices]
                weights_batch = sample_weights[batch_indices]

                scores = np.asarray(
                    X_batch @ self.weights
                ).ravel() + self.bias

                margins = y_batch * scores

                active = margins < 1

                hinge = np.maximum(0, 1 - margins)

                if self.regularization == "l1":
                    regularization_loss = (
                        self.lambda_param * np.sum(np.abs(self.weights))
                    )
                else:
                    regularization_loss = (
                        0.5 * self.lambda_param
                        * np.dot(self.weights, self.weights)
                    )

                batch_loss = (
                    regularization_loss
                    + np.mean(weights_batch * hinge)
                )

                total_loss += batch_loss
                batches += 1

                # L1 or L2 regularisation subgradient
                if self.regularization == "l1":
                    gradient_weights = (
                        self.lambda_param * np.sign(self.weights)
                    )
                else:
                    gradient_weights = (
                        self.lambda_param * self.weights
                    )

                gradient_bias = 0.0

                # Weighted hinge-loss subgradient
                if np.any(active):

                    active_labels = (
                        weights_batch[active] * y_batch[active]
                    )

                    gradient_weights -= np.asarray(
                        X_batch[active].T @ active_labels
                    ).ravel() / len(y_batch)

                    gradient_bias = (
                        -np.sum(active_labels) / len(y_batch)
                    )

                # Gradient descent update
                self.weights -= (
                    self.learning_rate * gradient_weights
                )

                self.bias -= (
                    self.learning_rate * gradient_bias
                )

            average_loss = total_loss / batches

            self.loss_history.append(average_loss)

            print(
                f"Epoch {epoch + 1}/{self.epochs} "
                f"- Loss: {average_loss:.5f}",
                flush=True
            )

        return self

    def decision_function(self, X):

        return (
            np.asarray(X @ self.weights).ravel()
            + self.bias
        )

    def predict(self, X):

        return np.where(
            self.decision_function(X) >= 0,
            1,
            -1
        )


# --------------------------------------------------
# 6. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

    actual_binary = np.where(actual == 1, 1, 0)
    predicted_binary = np.where(predicted == 1, 1, 0)

    result = {
        "model": name,

        "accuracy": accuracy_score(
            actual_binary, predicted_binary
        ),

        "precision": precision_score(
            actual_binary,
            predicted_binary,
            zero_division=0
        ),

        "recall": recall_score(
            actual_binary,
            predicted_binary,
            zero_division=0
        ),

        "f1": f1_score(
            actual_binary,
            predicted_binary,
            zero_division=0
        ),

        "macro_f1": f1_score(
            actual_binary,
            predicted_binary,
            average="macro",
            zero_division=0
        )
    }

    print(f"\n========== {name} ==========")

    print("Accuracy:", round(result["accuracy"], 4))
    print("Precision:", round(result["precision"], 4))
    print("Recall:", round(result["recall"], 4))
    print("F1:", round(result["f1"], 4))
    print("Macro-F1:", round(result["macro_f1"], 4))

    print("\nClassification Report:")

    print(
        classification_report(
            actual_binary,
            predicted_binary,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            actual_binary,
            predicted_binary
        )
    )

    return result


# --------------------------------------------------
# 7. HYPERPARAMETER EXPERIMENTS
# --------------------------------------------------

print("\n========== SVM HYPERPARAMETER EXPERIMENTS ==========")

experiments = [
    {"learning_rate": 0.001, "lambda_param": 0.001},
    {"learning_rate": 0.01, "lambda_param": 0.001},
    {"learning_rate": 0.1, "lambda_param": 0.001},
    {"learning_rate": 0.5, "lambda_param": 0.001},
    {"learning_rate": 0.1, "lambda_param": 0.0},
    {"learning_rate": 0.1, "lambda_param": 0.1},
    {"learning_rate": 0.1, "lambda_param": 0.001, "regularization": "l1"}
]

experiment_results = []
trained_models = []

for number, experiment in enumerate(experiments, start=1):

    print(
        f"\nExperiment {number}: {experiment}",
        flush=True
    )

    model = LinearSVM(
        learning_rate=experiment["learning_rate"],
        lambda_param=experiment["lambda_param"],
        epochs=30,
        batch_size=1024,
        seed=SEED,
        regularization=experiment.get("regularization", "l2")
    )

    start_time = time.perf_counter()

    model.fit(X_train, y_train_svm)

    training_time = time.perf_counter() - start_time

    # Validation predictions
    val_predictions = model.predict(X_val)

    val_scores = model.decision_function(X_val)

    # Diagnostic information for EACH experiment
    print("\n--- Diagnostic Information ---")

    print(
        "Positive predictions:",
        np.sum(val_predictions == 1)
    )

    print(
        "Negative predictions:",
        np.sum(val_predictions == -1)
    )

    print("Score minimum:", np.min(val_scores))
    print("Score maximum:", np.max(val_scores))
    print("Score mean:", np.mean(val_scores))

    print(
        "Weight norm:",
        np.linalg.norm(model.weights)
    )

    print(
        "Training time:",
        round(training_time, 3),
        "seconds"
    )

    # Evaluate this experiment
    metrics = evaluate_model(
        f"Validation SVM - Experiment {number}",
        y_val_svm,
        val_predictions
    )

    experiment_results.append({
        "experiment": number,
        "learning_rate": experiment["learning_rate"],
        "lambda_param": experiment["lambda_param"],
        "regularization": model.regularization,
        "epochs": model.epochs,
        "training_time_seconds": training_time,
        "positive_predictions": int(
            np.sum(val_predictions == 1)
        ),
        "negative_predictions": int(
            np.sum(val_predictions == -1)
        ),
        "weight_norm": np.linalg.norm(model.weights),
        "score_min": np.min(val_scores),
        "score_max": np.max(val_scores),
        **metrics
    })

    trained_models.append(model)


# --------------------------------------------------
# 8. SELECT BEST MODEL USING VALIDATION MACRO-F1
# --------------------------------------------------

experiment_df = pd.DataFrame(experiment_results)

best_index = experiment_df["macro_f1"].idxmax()

best_model = trained_models[best_index]

print("\n========== HYPERPARAMETER COMPARISON ==========")

print(
    experiment_df[
        [
            "experiment",
            "learning_rate",
            "lambda_param",
            "macro_f1",
            "training_time_seconds"
        ]
    ].to_string(index=False)
)

print("\n========== BEST HYPERPARAMETERS ==========")

print(experiment_df.loc[best_index].to_string())


# --------------------------------------------------
# 9. FINAL TEST EVALUATION
# --------------------------------------------------

print("\n========== FINAL TEST EVALUATION ==========")

test_predictions = best_model.predict(X_test)

test_result = evaluate_model(
    "SVM FROM SCRATCH - TEST RESULTS",
    y_test_svm,
    test_predictions
)


# --------------------------------------------------
# 10. SCIKIT-LEARN LINEARSVC BENCHMARK
# --------------------------------------------------

print("\n========== SKLEARN LINEARSVC BENCHMARK ==========")

benchmark = LinearSVC(
    C=1.0,
    class_weight="balanced",
    max_iter=3000,
    random_state=SEED
)

benchmark_start = time.perf_counter()

benchmark.fit(X_train, y_train)

benchmark_training_time = (
    time.perf_counter() - benchmark_start
)

benchmark_predictions = benchmark.predict(X_test)

benchmark_result = evaluate_model(
    "SKLEARN LINEARSVC - TEST RESULTS",
    y_test,
    benchmark_predictions
)

benchmark_result["training_time_seconds"] = (
    benchmark_training_time
)

test_result["training_time_seconds"] = (
    experiment_df.loc[
        best_index, "training_time_seconds"
    ]
)


# --------------------------------------------------
# 11. SAVE RESULTS
# --------------------------------------------------

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

experiment_df.to_csv(
    output_dir / "svm_hyperparameter_results.csv",
    index=False
)

comparison = pd.DataFrame([
    test_result,
    benchmark_result
])

comparison.to_csv(
    output_dir / "svm_comparison.csv",
    index=False
)


# --------------------------------------------------
# 12. PLOT ALL SIX LOSS CURVES
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for number, model in enumerate(trained_models, start=1):

    plt.plot(
        range(1, model.epochs + 1),
        model.loss_history,
        marker="o",
        label=(
            f"Exp {number}: LR={model.learning_rate}, "
            f"Lambda={model.lambda_param}"
        )
    )

plt.xlabel("Epoch")
plt.ylabel("Average Training Loss")

plt.title(
    "SVM Hyperparameter Experiments - Loss Curves"
)

plt.legend(fontsize=8)
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "svm_loss_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. SAVE FINAL OUTPUTS
# --------------------------------------------------

print("\n========== SAVED OUTPUTS ==========")

print("results/svm_hyperparameter_results.csv")
print("results/svm_comparison.csv")
print("results/svm_loss_curve.png")

print("\nSVM experiments completed successfully.")
