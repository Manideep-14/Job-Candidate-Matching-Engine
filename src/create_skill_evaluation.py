
import pandas as pd
from pathlib import Path

# 50 manually labelled positive skill pairs
positive_pairs = [
    ("ML", "Machine Learning"),
    ("Py", "Python"),
    ("MS Excel", "Excel"),
    ("Microsoft Excel", "Excel"),
    ("PowerBI", "Power BI"),
    ("Microsoft PowerPoint", "PowerPoint"),
    ("JS", "JavaScript"),
    ("ReactJS", "React"),
    ("NodeJS", "Node.js"),
    ("CPP", "C++"),
    ("C sharp", "C#"),
    ("Structured Query Language", "SQL"),
    ("NLP", "Natural Language Processing"),
    ("AI", "Artificial Intelligence"),
    ("DL", "Deep Learning"),
    ("CV", "Computer Vision"),
    ("SKLearn", "Scikit-learn"),
    ("Tensor Flow", "TensorFlow"),
    ("Py Torch", "PyTorch"),
    ("Num py", "NumPy"),
    ("Power BI", "Power BI"),
    ("Data Analytics", "Data Analysis"),
    ("Statistical Analysis", "Statistics"),
    ("MS Excel", "Microsoft Excel"),
    ("Talent Acquisition", "Recruitment"),
    ("HR", "Human Resources"),
    ("Team Leadership", "Leadership"),
    ("Verbal Communication", "Communication"),
    ("Adobe Photoshop", "Photoshop"),
    ("Adobe Illustrator", "Illustrator"),
    ("Data Visualisation", "Data Visualization"),
    ("Project Management", "Project Management"),
    ("Financial Analysis", "Financial Analysis"),
    ("Customer Service", "Customer Service"),
    ("Business Development", "Business Development"),
    ("Risk Management", "Risk Management"),
    ("Healthcare Administration", "Healthcare Administration"),
    ("Patient Records", "Patient Records"),
    ("Graphic Design", "Graphic Design"),
    ("Bookkeeping", "Bookkeeping"),
    ("Data Science", "Data Science"),
    ("Data Analysis", "Data Analysis"),
    ("Java", "Java"),
    ("Tableau", "Tableau"),
    ("Pandas", "Pandas"),
    ("Matplotlib", "Matplotlib"),
    ("GitHub", "Git"),
    ("Auditing", "Auditing"),
    ("Budgeting", "Budgeting"),
    ("Forecasting", "Forecasting")
]

# 50 manually labelled negative skill pairs
negative_pairs = [
    ("Python", "Java"),
    ("Python", "SQL"),
    ("Java", "JavaScript"),
    ("C++", "C#"),
    ("HTML", "CSS"),
    ("React", "Angular"),
    ("Node.js", "Python"),
    ("Machine Learning", "Deep Learning"),
    ("Artificial Intelligence", "Data Analysis"),
    ("NLP", "Computer Vision"),
    ("TensorFlow", "PyTorch"),
    ("Pandas", "NumPy"),
    ("Excel", "Tableau"),
    ("Power BI", "Photoshop"),
    ("Statistics", "Accounting"),
    ("Financial Analysis", "Graphic Design"),
    ("Recruitment", "Marketing"),
    ("Leadership", "Communication"),
    ("Sales", "Banking"),
    ("Auditing", "Bookkeeping"),
    ("Budgeting", "Forecasting"),
    ("Healthcare Administration", "Human Resources"),
    ("Patient Records", "Customer Service"),
    ("Risk Management", "Project Management"),
    ("Data Science", "Graphic Design"),
    ("SQL", "NoSQL"),
    ("Git", "GitHub Actions"),
    ("Python", "JavaScript"),
    ("C", "C++"),
    ("CSS", "SCSS"),
    ("Tableau", "Power BI"),
    ("Photoshop", "Illustrator"),
    ("Marketing", "Sales"),
    ("Accounting", "Banking"),
    ("Recruitment", "Payroll"),
    ("Data Visualization", "Data Cleaning"),
    ("Deep Learning", "Statistics"),
    ("Machine Learning", "Data Mining"),
    ("Excel", "Access"),
    ("Communication", "Negotiation"),
    ("Forecasting", "Financial Modelling"),
    ("Python", "PyTorch"),
    ("NumPy", "Pandas"),
    ("HTML", "JavaScript"),
    ("React", "Node.js"),
    ("Bookkeeping", "Auditing"),
    ("Customer Service", "Client Management"),
    ("Business Development", "Project Management"),
    ("Computer Vision", "Natural Language Processing"),
    ("Artificial Intelligence", "Statistics")
]

records = []

for skill1, skill2 in positive_pairs:
    records.append({
        "skill1": skill1,
        "skill2": skill2,
        "label": 1
    })

for skill1, skill2 in negative_pairs:
    records.append({
        "skill1": skill1,
        "skill2": skill2,
        "label": 0
    })

df = pd.DataFrame(records)

# Save the labelled evaluation dataset
output_path = Path("data/raw/skill_pairs_labeled.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("========== SKILL EVALUATION DATASET ==========")
print("Total skill pairs:", len(df))
print("Positive pairs:", int(df["label"].sum()))
print("Negative pairs:", int((df["label"] == 0).sum()))
print("Duplicate pairs:", df.duplicated(
    subset=["skill1", "skill2"]
).sum())
print("Saved to:", output_path)
