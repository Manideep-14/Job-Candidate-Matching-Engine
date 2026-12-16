
import time
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

SEED = 42
np.random.seed(SEED)

print("Loading labelled JD-CV pairs...", flush=True)

train = pd.read_csv("data/processed/pairs/train_pairs.csv")
validation = pd.read_csv("data/processed/pairs/validation_pairs.csv")
test = pd.read_csv("data/processed/pairs/test_pairs.csv")


# --------------------------------------------------
# 1. PREPARE TEXT AND LABELS
# --------------------------------------------------

def combine_text(data):
    return (
        data["job_description"].fillna("").astype(str)
        + " "
        + data["resume_text"].fillna("").astype(str)
    )


X_train_text = combine_text(train)
X_val_text = combine_text(validation)
X_test_text = combine_text(test)

y_train = train["label"].to_numpy(dtype=np.float32)
y_val = validation["label"].to_numpy(dtype=np.float32)
y_test = test["label"].to_numpy(dtype=np.float32)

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
# 3. FEED-FORWARD NEURAL NETWORK
# --------------------------------------------------

class NeuralNetwork:

    def __init__(
        self,
        input_size,
        hidden_size=64,
        learning_rate=0.01,
        epochs=10,
        batch_size=512,
        seed=42
    ):

        rng = np.random.default_rng(seed)

        # He initialisation for ReLU hidden layer
        self.W1 = rng.normal(
            0,
            np.sqrt(2 / input_size),
            (input_size, hidden_size)
        )

        self.b1 = np.zeros((1, hidden_size))

        self.W2 = rng.normal(
            0,
            np.sqrt(1 / hidden_size),
            (hidden_size, 1)
        )

        self.b2 = np.zeros((1, 1))

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.train_losses = []
        self.val_losses = []

        self.training_time_seconds = 0.0

    def sigmoid(self, z):

        z = np.clip(z, -30, 30)

        return 1 / (1 + np.exp(-z))

    def forward(self, X):

        # Hidden layer
        Z1 = np.asarray(X @ self.W1) + self.b1

        A1 = np.maximum(0, Z1)

        # Output layer
        Z2 = A1 @ self.W2 + self.b2

        A2 = self.sigmoid(Z2)

        return Z1, A1, A2

    def calculate_loss(self, y_true, probabilities):

        probabilities = np.clip(
            probabilities,
            1e-8,
            1 - 1e-8
        )

        loss = -np.mean(
            self.positive_weight * y_true *
            np.log(probabilities)
            + (1 - y_true) * np.log(1 - probabilities)
        )

        return float(loss)

    def fit(self, X_train, y_train, X_val, y_val):

        # Start timing training
        training_start = time.perf_counter()

        number_of_samples, input_size = X_train.shape

        positive_count = np.sum(y_train == 1)
        negative_count = np.sum(y_train == 0)

        self.positive_weight = (
            negative_count / positive_count
        )

        rng = np.random.default_rng(self.seed)

        for epoch in range(self.epochs):

            indices = rng.permutation(number_of_samples)

            for start in range(
                0,
                number_of_samples,
                self.batch_size
            ):

                batch_indices = indices[
                    start:start + self.batch_size
                ]

                X_batch = X_train[batch_indices]

                y_batch = y_train[
                    batch_indices
                ].reshape(-1, 1)

                batch_size = len(batch_indices)

                # Forward propagation
                Z1, A1, A2 = self.forward(X_batch)

                # Weighted binary cross-entropy gradient
                output_gradient = (
                    A2 * (
                        1 + (self.positive_weight - 1) * y_batch
                    )
                    - self.positive_weight * y_batch
                ) / batch_size

                # Output layer gradients
                dW2 = A1.T @ output_gradient

                db2 = np.sum(
                    output_gradient,
                    axis=0,
                    keepdims=True
                )

                # Hidden layer gradients
                hidden_gradient = output_gradient @ self.W2.T

                hidden_gradient *= (Z1 > 0)

                dW1 = np.asarray(
                    X_batch.T @ hidden_gradient
                )

                db1 = np.sum(
                    hidden_gradient,
                    axis=0,
                    keepdims=True
                )

                # Gradient descent updates
                self.W2 -= self.learning_rate * dW2
                self.b2 -= self.learning_rate * db2

                self.W1 -= self.learning_rate * dW1
                self.b1 -= self.learning_rate * db1

            # Training loss
            _, _, train_probabilities = self.forward(X_train)

            train_loss = self.calculate_loss(
                y_train.reshape(-1, 1),
                train_probabilities
            )

            # Validation loss
            _, _, val_probabilities = self.forward(X_val)

            val_loss = self.calculate_loss(
                y_val.reshape(-1, 1),
                val_probabilities
            )

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            print(
                f"Epoch {epoch + 1}/{self.epochs} "
                f"- Training Loss: {train_loss:.4f} "
                f"- Validation Loss: {val_loss:.4f}",
                flush=True
            )

        # Stop timing after training and loss calculations
        self.training_time_seconds = (
            time.perf_counter() - training_start
        )

        print(
            "\nNeural Network training time:",
            round(self.training_time_seconds, 4),
            "seconds",
            flush=True
        )

        return self

    def predict_proba(self, X):

        _, _, probabilities = self.forward(X)

        return probabilities.ravel()

    def predict(self, X, threshold=0.5):

        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).astype(int)


# --------------------------------------------------
# 4. EVALUATION
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

    result = {
        "model": name,

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "precision": precision_score(
            actual, predicted,
            zero_division=0
        ),

        "recall": recall_score(
            actual, predicted,
            zero_division=0
        ),

        "f1": f1_score(
            actual, predicted,
            zero_division=0
        ),

        "macro_f1": f1_score(
            actual, predicted,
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
            actual,
            predicted,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(confusion_matrix(actual, predicted))

    return result


# --------------------------------------------------
# 5. TRAIN NEURAL NETWORK
# --------------------------------------------------

print("\n========== TRAINING NEURAL NETWORK ==========")

model = NeuralNetwork(
    input_size=X_train.shape[1],
    hidden_size=64,
    learning_rate=0.01,
    epochs=10,
    batch_size=512,
    seed=SEED
)

model.fit(
    X_train,
    y_train,
    X_val,
    y_val
)


# --------------------------------------------------
# 6. VALIDATION EVALUATION
# --------------------------------------------------

val_predictions = model.predict(X_val)

validation_result = evaluate_model(
    "NEURAL NETWORK - VALIDATION",
    y_val,
    val_predictions
)


# --------------------------------------------------
# 7. TEST EVALUATION
# --------------------------------------------------

test_predictions = model.predict(X_test)

test_result = evaluate_model(
    "NEURAL NETWORK - TEST",
    y_test,
    test_predictions
)


# Attach training time to both records
validation_result["training_time_seconds"] = (
    model.training_time_seconds
)

test_result["training_time_seconds"] = (
    model.training_time_seconds
)


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

output_dir = Path("results")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

pd.DataFrame([
    validation_result,
    test_result
]).to_csv(
    output_dir / "neural_network_results.csv",
    index=False
)


# --------------------------------------------------
# 9. TRAINING AND VALIDATION LOSS CURVES
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, model.epochs + 1),
    model.train_losses,
    marker="o",
    label="Training Loss"
)

plt.plot(
    range(1, model.epochs + 1),
    model.val_losses,
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")

plt.title(
    "Neural Network Training and Validation Loss"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "neural_network_loss_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. SAVE CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    test_predictions
)

plt.figure(figsize=(6, 5))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Neural Network - Confusion Matrix"
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks(
    [0, 1],
    ["Non-relevant", "Relevant"]
)

plt.yticks(
    [0, 1],
    ["Non-relevant", "Relevant"]
)

for i in range(2):
    for j in range(2):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    output_dir / "neural_network_confusion_matrix.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. FINAL OUTPUT
# --------------------------------------------------

print("\n========== SAVED OUTPUTS ==========")

print("results/neural_network_results.csv")
print("results/neural_network_loss_curve.png")
print("results/neural_network_confusion_matrix.png")

print(
    "\nNeural Network training completed successfully."
)
