# Building a Job–Candidate Matching Engine

## Project Overview

This project develops an NLP-based Job–Candidate Matching Engine that automatically compares job descriptions with candidate resumes and ranks candidates according to their relevance.

The system combines traditional NLP techniques, semantic similarity, skill matching and machine learning classification to support candidate shortlisting.

The project also includes a sentiment analysis module that classifies candidate feedback as positive or negative.

## Objectives

- Preprocess and normalise resume and job description text.
- Extract skills, experience and education information from resumes.
- Compare TF-IDF and Word2Vec representations.
- Implement CBOW and Skip-gram Word2Vec models.
- Develop skill matching using string similarity techniques.
- Rank candidates using semantic similarity and skill matching.
- Implement a Linear SVM from scratch.
- Develop a feed-forward neural network.
- Perform sentiment analysis on candidate feedback.
- Build an interactive job–candidate matching demonstration.

## Dataset

### Resume Dataset

**Source:** [LiveCareer Resume Dataset – Hugging Face](https://huggingface.co/datasets/opensporks/resumes)

- Original resumes: 2,484
- Resume categories: 24
- Cleaned resumes: 2,481
- Training candidates: 1,736
- Validation candidates: 372
- Testing candidates: 373

### Job Descriptions

Ten realistic job descriptions were prepared across different job categories. Each description contains job responsibilities, required skills and qualifications.

### Feedback Dataset

A synthetic dataset containing 400 feedback messages was created for positive and negative sentiment classification.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- NLTK
- Gensim
- Matplotlib
- Regular Expressions
- TF-IDF
- Word2Vec
- Linear SVM
- Feed-Forward Neural Network

## Project Workflow

### 1. Data Preparation and Preprocessing

The resume dataset was inspected, cleaned and prepared for NLP processing.

Operations included:
- Handling empty and duplicate resumes.
- Removing detected email addresses, URLs and phone-number patterns.
- Removing HTML and unnecessary formatting.
- Lowercasing and tokenisation.
- Stop-word removal while preserving negation words.
- Lemmatization.

The processed dataset contains 2,481 resumes, approximately 1.47 million tokens and a vocabulary of 30,819 unique tokens.

Skills were extracted using a predefined skill lexicon containing 51 canonical skills and their aliases.

Experience and education text were extracted using keyword-based heuristics. These extractions are approximate because the source resumes do not consistently contain structured section headings.

Candidate-level splitting was used to prevent candidates from appearing in multiple data splits.

### 2. Text Representation: TF-IDF and Word2Vec

Two text representation approaches were evaluated.

**TF-IDF**
- Unigram and bigram features.
- Maximum vocabulary size of 20,000.
- Sublinear term-frequency scaling.

**Word2Vec**
- CBOW and Skip-gram architectures.
- Embedding dimensions: 100 and 200.
- Context windows: 5 and 10.
- Mean pooling and TF-IDF-weighted mean pooling.
- Out-of-vocabulary handling.

The Word2Vec configurations were compared using downstream job–candidate similarity scores.

### 3. Skill Matching

A skill lexicon containing 51 canonical skills and aliases was developed.

Two string similarity approaches were evaluated:

- Jaccard similarity using character trigrams.
- Levenshtein similarity.

Evaluation used 100 manually labelled skill pairs.

| Method | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Jaccard | 1.0000 | 0.6200 | 0.7654 |
| Levenshtein | 0.9024 | 0.7400 | 0.8132 |

### 4. Candidate Ranking

Candidates were ranked using semantic similarity and skill matching.

The evaluated configurations included:
- Semantic-only ranking.
- Skill-only ranking.
- Word2Vec-only ranking.
- Combined semantic and skill ranking.

Evaluation metrics included Precision@5, Precision@10, Recall@10, MAP, NDCG@10 and MRR.

**Ranking results**

| Configuration | Precision@10 | Recall@10 | MAP | NDCG@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Combined | 0.47 | 0.2729 | 0.4079 | 0.4858 | 0.7583 |
| Semantic-only | 0.54 | 0.3128 | 0.4401 | 0.5414 | 0.7283 |
| Skill-only | 0.27 | 0.1587 | 0.2121 | 0.2720 | 0.4517 |
| Word2Vec-only | 0.41 | 0.2382 | 0.3545 | 0.4381 | 0.6700 |

Semantic-only ranking achieved the strongest results on most ranking metrics, while combined ranking achieved the highest MRR.

### 5. Linear SVM from Scratch

A custom Linear SVM classifier was implemented using NumPy.

Implementation includes:
- Hinge loss.
- L2 regularisation.
- L1 regularisation.
- Mini-batch subgradient optimisation.
- Class weighting for imbalanced labels.
- Learning-rate and regularisation experiments.

Seven configurations were evaluated, including six L2 experiments and one L1 experiment.

The best custom SVM configuration used:
- Learning rate: 0.5
- Lambda: 0.001
- Regularisation: L2

**Test results**

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Custom Linear SVM | 0.6255 | 0.4557 |
| Scikit-learn LinearSVC | 0.7836 | 0.5444 |

The L1 experiment was also compared with L2 regularisation to examine their effect on model performance.

### 6. Feed-Forward Neural Network

A feed-forward neural network was implemented using NumPy.

Architecture:
- Input layer: 5,000 TF-IDF features.
- Hidden layer: 64 neurons with ReLU activation.
- Output layer: Sigmoid activation.
- Weighted binary cross-entropy loss.
- Mini-batch training.

Test performance:
- Accuracy: 0.5874
- Macro-F1: 0.4183
- Training time: approximately 3.74 seconds.

### 7. Sentiment Analysis

A sentiment classification module was developed using synthetic candidate feedback messages.

The dataset contains:
- 400 feedback messages.
- 200 positive samples.
- 200 negative samples.

Group-based splitting was used to reduce template leakage.

The evaluated approaches were:
- TF-IDF + SVM.
- Word2Vec + SVM.
- TF-IDF + Neural Network.
- Word2Vec + Neural Network.

**Results**

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + SVM | 0.9000 | 0.8990 |
| Word2Vec + SVM | 0.3833 | 0.3832 |
| TF-IDF + NN | 0.5167 | 0.4334 |
| Word2Vec + NN | 0.4667 | 0.4661 |

TF-IDF + SVM achieved the highest macro-F1 score in this sentiment experiment.

### 8. Interactive Demonstration

The project includes an interactive command-line demonstration.

The user selects a job ID, and the system:
1. Loads the selected job description.
2. Extracts required skills.
3. Calculates semantic similarity between the job and resumes.
4. Calculates skill matching scores.
5. Generates combined candidate ranking scores.
6. Estimates candidate suitability using a calibrated Linear SVM.
7. Displays the top 10 candidates.
8. Optionally classifies feedback as positive or negative.

The full candidate ranking is saved as:

`results/demo_ranked_candidates.csv`

The suitability classifier uses labelled training pairs and category-derived proxy labels. Its outputs are estimates based on those labels, not real-world hiring probabilities.

## Project Structure

```text
NLP_Job_Matching/
│
├── data/
│   ├── raw/
│   │   ├── resumes.csv
│   │   ├── job_descriptions.csv
│   │   ├── skill_lexicon.csv
│   │   ├── skill_pairs_labeled.csv
│   │   └── feedback.csv
│   │
│   └── processed/
│       ├── cleaned_resumes.csv
│       ├── preprocessed_resumes.csv
│       ├── resumes_with_extracted_sections.csv
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       └── pairs/
│
├── src/
│   ├── clean_dataset.py
│   ├── preprocess_dataset.py
│   ├── extract_resume_sections.py
│   ├── split_dataset.py
│   ├── create_pairs.py
│   ├── inspect_dataset.py
│   ├── tfidf_baseline.py
│   ├── word2vec_experiments.py
│   ├── skill_matching.py
│   ├── create_skill_evaluation.py
│   ├── ranking_engine.py
│   ├── error_analysis.py
│   ├── skill_error_analysis.py
│   ├── svm_from_scratch.py
│   ├── neural_network.py
│   ├── sentiment_analysis.py
│   ├── generate_feedback.py
│   ├── privacy_audit.py
│   └── demo.py
│
├── results/
│   ├── ranking_summary.csv
│   ├── ranking_metrics_by_job.csv
│   ├── word2vec_comparison.csv
│   ├── skill_matching_results.csv
│   ├── svm_hyperparameter_results.csv
│   ├── svm_comparison.csv
│   ├── neural_network_results.csv
│   ├── sentiment_model_comparison.csv
│   └── demo_ranked_candidates.csv
│
├── README.md
├── requirements.txt
├── decision_log.md
└── report.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd NLP_Job_Matching
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS/Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the interactive demo

```bash
python src/demo.py
```

Select one of the available job IDs, such as `JD01`, when prompted.

### 5. Run individual project modules

Examples:

```bash
python src/clean_dataset.py
python src/preprocess_dataset.py
python src/extract_resume_sections.py
python src/word2vec_experiments.py
python src/skill_matching.py
python src/ranking_engine.py
python src/svm_from_scratch.py
python src/neural_network.py
python src/sentiment_analysis.py
```

Run the preprocessing and dataset preparation stages before downstream experiments if starting from the raw data.

## Reproducibility

- Random seed: 42, where applicable.
- Candidate-level train, validation and test splitting.
- Group-based splitting for synthetic sentiment data.
- Experiment results are saved in the `results/` directory.
- Dependencies are listed in `requirements.txt`.

## Limitations

- Resume-category matching is used as a proxy relevance label and does not represent actual recruiter judgements.
- Keyword-based experience and education extraction is approximate.
- Skill matching may produce false positives and false negatives.
- Word2Vec performance depends on vocabulary coverage and training data.
- The synthetic sentiment dataset does not fully represent real recruitment feedback.
- Suitability classifier outputs are estimates based on proxy labels, not actual hiring probabilities.
- Further evaluation using manually assessed candidate–job relevance data is needed.

## Conclusion

The project demonstrates an end-to-end NLP-based job–candidate matching workflow, combining text preprocessing, TF-IDF, Word2Vec, skill matching, candidate ranking, machine learning classification and sentiment analysis.

The interactive demonstration brings these components together to provide ranked candidate shortlists and supporting matching scores.

The results also highlight the limitations of proxy labels, text-based skill matching and synthetic feedback, providing opportunities for future improvements.
