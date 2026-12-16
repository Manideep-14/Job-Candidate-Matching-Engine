
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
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
from gensim.models import Word2Vec
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)

print("Loading improved feedback dataset...")

data = pd.read_csv("data/raw/feedback.csv")

texts = data["feedback_text"].fillna("").astype(str).to_numpy()
labels = data["label"].to_numpy(dtype=int)
groups = data["group_id"].to_numpy()

print("Total feedback:", len(data))
print("Unique feedback:", data["feedback_text"].nunique())
print("Sentiment distribution:")
print(data["sentiment"].value_counts())


# Group-based train, validation and test split
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=SEED
)

train_indices, temp_indices = next(
    split1.split(texts, labels, groups)
)

split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=SEED
)

val_relative, test_relative = next(
    split2.split(
        texts[temp_indices],
        labels[temp_indices],
        groups[temp_indices]
    )
)

val_indices = temp_indices[val_relative]
test_indices = temp_indices[test_relative]

X_train_text = texts[train_indices].tolist()
X_val_text = texts[val_indices].tolist()
X_test_text = texts[test_indices].tolist()

y_train = labels[train_indices]
y_val = labels[val_indices]
y_test = labels[test_indices]

train_groups = set(groups[train_indices])
val_groups = set(groups[val_indices])
test_groups = set(groups[test_indices])

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

print("\nTraining samples:", len(X_train_text))
print("Validation samples:", len(X_val_text))
print("Testing samples:", len(X_test_text))
print("Group overlap check: PASSED")

print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts())


# Evaluation function
def evaluate_model(name, actual, predicted):

    result = {
        "model": name,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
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
    print(classification_report(
        actual,
        predicted,
        target_names=["Negative", "Positive"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted))

    return result


# TF-IDF features
print("\nCreating TF-IDF features...")

tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    min_df=1,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train_text)
X_val_tfidf = tfidf.transform(X_val_text)
X_test_tfidf = tfidf.transform(X_test_text)

print("TF-IDF vocabulary:", len(tfidf.vocabulary_))


# Word2Vec training on training data only
print("\nTraining Word2Vec...")

tokenized_train = [
    text.lower().split() for text in X_train_text
]

word2vec = Word2Vec(
    sentences=tokenized_train,
    vector_size=100,
    window=5,
    min_count=1,
    workers=1,
    sg=1,
    seed=SEED,
    epochs=50
)


def get_word2vec_vector(text, model):

    tokens = text.lower().split()

    vectors = [
        model.wv[token]
        for token in tokens
        if token in model.wv
    ]

    if not vectors:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)


X_train_w2v = np.array([
    get_word2vec_vector(text, word2vec)
    for text in X_train_text
])

X_val_w2v = np.array([
    get_word2vec_vector(text, word2vec)
    for text in X_val_text
])

X_test_w2v = np.array([
    get_word2vec_vector(text, word2vec)
    for text in X_test_text
])


# Standardise Word2Vec features
scaler = StandardScaler()

X_train_w2v = scaler.fit_transform(X_train_w2v)
X_val_w2v = scaler.transform(X_val_w2v)
X_test_w2v = scaler.transform(X_test_w2v)


# SVM with TF-IDF
print("\n========== TF-IDF + SVM ==========")

svm_tfidf = LinearSVC(
    class_weight="balanced",
    random_state=SEED,
    max_iter=5000
)

svm_tfidf.fit(X_train_tfidf, y_train)

svm_tfidf_predictions = svm_tfidf.predict(X_test_tfidf)

result_tfidf_svm = evaluate_model(
    "TF-IDF + SVM",
    y_test,
    svm_tfidf_predictions
)


# SVM with Word2Vec
print("\n========== WORD2VEC + SVM ==========")

svm_w2v = LinearSVC(
    class_weight="balanced",
    random_state=SEED,
    max_iter=5000
)

svm_w2v.fit(X_train_w2v, y_train)

svm_w2v_predictions = svm_w2v.predict(X_test_w2v)

result_w2v_svm = evaluate_model(
    "Word2Vec + SVM",
    y_test,
    svm_w2v_predictions
)


# Neural network implemented with NumPy
class FeedbackNN:

    def __init__(
        self,
        input_size,
        hidden_size=32,
        learning_rate=0.01,
        epochs=40,
        seed=42
    ):

        rng = np.random.default_rng(seed)

        self.W1 = rng.normal(
            0, np.sqrt(2 / input_size),
            (input_size, hidden_size)
        )
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = rng.normal(
            0, np.sqrt(1 / hidden_size),
            (hidden_size, 1)
        )
        self.b2 = np.zeros((1, 1))

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.loss_history = []

    def sigmoid(self, z):
        z = np.clip(z, -30, 30)
        return 1 / (1 + np.exp(-z))

    def forward(self, X):

        Z1 = X @ self.W1 + self.b1
        A1 = np.maximum(0, Z1)

        Z2 = A1 @ self.W2 + self.b2
        A2 = self.sigmoid(Z2)

        return Z1, A1, A2

    def fit(self, X, y):

        y = y.reshape(-1, 1)
        sample_count = len(y)

        for epoch in range(self.epochs):

            Z1, A1, A2 = self.forward(X)

            clipped = np.clip(A2, 1e-8, 1 - 1e-8)

            loss = -np.mean(
                y * np.log(clipped)
                + (1 - y) * np.log(1 - clipped)
            )

            self.loss_history.append(loss)

            # Backpropagation
            dZ2 = (A2 - y) / sample_count
            dW2 = A1.T @ dZ2
            db2 = np.sum(dZ2, axis=0, keepdims=True)

            dA1 = dZ2 @ self.W2.T
            dZ1 = dA1 * (Z1 > 0)

            dW1 = X.T @ dZ1
            db1 = np.sum(dZ1, axis=0, keepdims=True)

            # Gradient descent
            self.W2 -= self.learning_rate * dW2
            self.b2 -= self.learning_rate * db2
            self.W1 -= self.learning_rate * dW1
            self.b1 -= self.learning_rate * db1

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{self.epochs} "
                    f"- Loss: {loss:.4f}",
                    flush=True
                )

        return self

    def predict(self, X):
        _, _, probabilities = self.forward(X)
        return (probabilities.ravel() >= 0.5).astype(int)


# TF-IDF neural network
print("\n========== TF-IDF + NEURAL NETWORK ==========")

nn_tfidf = FeedbackNN(
    input_size=X_train_tfidf.shape[1],
    hidden_size=32,
    epochs=40
)

nn_tfidf.fit(X_train_tfidf.toarray(), y_train)

nn_tfidf_predictions = nn_tfidf.predict(
    X_test_tfidf.toarray()
)

result_tfidf_nn = evaluate_model(
    "TF-IDF + Neural Network",
    y_test,
    nn_tfidf_predictions
)


# Word2Vec neural network
print("\n========== WORD2VEC + NEURAL NETWORK ==========")

nn_w2v = FeedbackNN(
    input_size=X_train_w2v.shape[1],
    hidden_size=32,
    epochs=40
)

nn_w2v.fit(X_train_w2v, y_train)

nn_w2v_predictions = nn_w2v.predict(X_test_w2v)

result_w2v_nn = evaluate_model(
    "Word2Vec + Neural Network",
    y_test,
    nn_w2v_predictions
)


# Save comparison results
results = pd.DataFrame([
    result_tfidf_svm,
    result_w2v_svm,
    result_tfidf_nn,
    result_w2v_nn
])

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

results.to_csv(
    output_dir / "sentiment_model_comparison.csv",
    index=False
)


# Save confusion matrices
models = [
    ("tfidf_svm", svm_tfidf_predictions),
    ("word2vec_svm", svm_w2v_predictions),
    ("tfidf_nn", nn_tfidf_predictions),
    ("word2vec_nn", nn_w2v_predictions)
]

for name, predictions in models:

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], ["Negative", "Positive"])
    plt.yticks([0, 1], ["Negative", "Positive"])

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center"
            )

    plt.tight_layout()
    plt.savefig(
        output_dir / f"{name}_confusion_matrix.png",
        dpi=300
    )
    plt.close()


# Save neural network loss curves
plt.figure(figsize=(7, 4))
plt.plot(nn_tfidf.loss_history, label="TF-IDF NN")
plt.plot(nn_w2v.loss_history, label="Word2Vec NN")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Sentiment Neural Network Training Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "sentiment_nn_loss_curve.png",
    dpi=300
)
plt.close()


print("\n========== FINAL SENTIMENT COMPARISON ==========")
print(results.round(4).to_string(index=False))

print("\nSaved:")
print("results/sentiment_model_comparison.csv")
print("results/*_confusion_matrix.png")
print("results/sentiment_nn_loss_curve.png")

print("\nSentiment analysis completed.")
