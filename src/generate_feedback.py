
import pandas as pd
import random
from pathlib import Path

random.seed(42)

positive_templates = [
    "The recruitment process was smooth and communication was excellent.",
    "The interviewer was professional and made me comfortable.",
    "I received timely updates about my application.",
    "The job responsibilities were explained clearly.",
    "The HR team was helpful and answered my questions.",
    "The technical interview was challenging but fair.",
    "The application process was simple and convenient.",
    "The recruiter provided useful information about the role.",
    "The interview panel was friendly and well prepared.",
    "I appreciated the constructive feedback after the interview.",
    "The company treated candidates with respect.",
    "The selection process was transparent and organised.",
    "The interview schedule was convenient and punctual.",
    "The recruiter explained the salary and benefits clearly.",
    "The overall candidate experience was very positive.",
    "The hiring team communicated expectations effectively.",
    "The interview questions were relevant to my experience.",
    "The recruitment staff were supportive throughout.",
    "The company provided a clear job description.",
    "I enjoyed interacting with the interview panel."
]

negative_templates = [
    "The recruitment process was confusing and poorly organised.",
    "The interviewer was rude and unprofessional.",
    "I received no updates after submitting my application.",
    "The job responsibilities were unclear and misleading.",
    "The HR team did not answer my questions.",
    "The technical interview was unfair and unrelated to the role.",
    "The application process was difficult and frustrating.",
    "The recruiter provided incorrect information.",
    "The interview panel seemed unprepared.",
    "I never received feedback after the interview.",
    "The company treated candidates disrespectfully.",
    "The selection process lacked transparency.",
    "The interview schedule was repeatedly delayed.",
    "The salary and benefits were not explained properly.",
    "The overall candidate experience was disappointing.",
    "The hiring team communicated poorly.",
    "The interview questions were irrelevant to my skills.",
    "The recruitment staff were unhelpful.",
    "The company provided a misleading job description.",
    "I had a frustrating experience with the interview panel."
]

positive_variations = [
    "Everything went well.",
    "I was satisfied with the experience.",
    "The process was handled professionally.",
    "I would recommend this recruitment process.",
    "The experience met my expectations.",
    "I appreciated the support provided.",
    "The process was clear and efficient.",
    "I had a pleasant experience.",
    "The team handled everything effectively.",
    "I was happy with the communication."
]

negative_variations = [
    "I was unhappy with the experience.",
    "The process did not meet my expectations.",
    "I would not recommend this process.",
    "The experience was disappointing.",
    "The communication was very poor.",
    "I did not receive proper support.",
    "The process was stressful and inefficient.",
    "I had a frustrating experience.",
    "The team handled everything poorly.",
    "I was dissatisfied with the communication."
]

rows = []
used_texts = set()

def add_feedback(templates, variations, sentiment, label):

    for group_number, template in enumerate(templates, start=1):

        for variation_number, variation in enumerate(
            variations, start=1
        ):

            text = f"{template} {variation}"

            if text not in used_texts:
                used_texts.add(text)

                rows.append({
                    "feedback_text": text,
                    "sentiment": sentiment,
                    "label": label,
                    "group_id": f"{sentiment}_{group_number}"
                })


add_feedback(
    positive_templates,
    positive_variations,
    "positive",
    1
)

add_feedback(
    negative_templates,
    negative_variations,
    "negative",
    0
)

random.shuffle(rows)

feedback = pd.DataFrame(rows)

output_path = Path("data/raw/feedback.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

feedback.to_csv(output_path, index=False)

print("Improved feedback dataset created.")
print("Total feedback:", len(feedback))
print("Unique feedback:", feedback["feedback_text"].nunique())

print("\nSentiment distribution:")
print(feedback["sentiment"].value_counts())

print("\nUnique groups:", feedback["group_id"].nunique())

print("\nSaved to:", output_path)
