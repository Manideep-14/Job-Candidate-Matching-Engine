
import pandas as pd
import re
import nltk
from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

print("Loading cleaned dataset...")

df = pd.read_csv("data/processed/cleaned_resumes.csv")

# Initialise NLP tools
stop_words = set(stopwords.words("english"))

# Keep negation words because they can affect meaning
stop_words.discard("not")
stop_words.discard("no")
stop_words.discard("nor")

lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = str(text).lower()

    # Tokenisation: preserve technical terms such as C++ and C#
    tokens = re.findall(r"c\+\+|c#|\.net|[a-z][a-z0-9]*", text)

    # Remove stop words and lemmatise
    processed_tokens = []

    for token in tokens:
        if token not in stop_words:
            token = lemmatizer.lemmatize(token, pos="v")
            token = lemmatizer.lemmatize(token, pos="n")
            processed_tokens.append(token)

    return " ".join(processed_tokens)

print("Preprocessing resume text...")

df["processed_text"] = df["Resume_str"].apply(preprocess_text)

# Remove records with no usable processed text
df = df[df["processed_text"].str.strip() != ""]

# Calculate basic corpus statistics
total_resumes = len(df)
total_tokens = sum(df["processed_text"].str.split().str.len())
vocabulary = set(
    token
    for text in df["processed_text"]
    for token in text.split()
)

average_tokens = total_tokens / total_resumes if total_resumes else 0

# Save processed dataset
output_path = Path("data/processed/preprocessed_resumes.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("\n========== PREPROCESSING SUMMARY ==========")
print("Total processed resumes:", total_resumes)
print("Total tokens:", total_tokens)
print("Vocabulary size:", len(vocabulary))
print("Average tokens per resume:", round(average_tokens, 2))
print("Output file:", output_path)
print("Resume contents were not printed.")
