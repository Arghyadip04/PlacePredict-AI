
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 2000

data = pd.DataFrame({
    "cgpa": rng.uniform(5, 10, n).round(2),
    "ssc_percentage": rng.integers(50, 100, n),
    "hsc_percentage": rng.integers(50, 100, n),
    "internships": rng.integers(0, 4, n),
    "projects": rng.integers(0, 7, n),
    "certifications": rng.integers(0, 6, n),
    "aptitude_score": rng.integers(30, 101, n),
    "communication_score": rng.integers(1, 11, n),
    "technical_score": rng.integers(30, 101, n),
    "backlogs": rng.integers(0, 4, n)
})

score = (
    data["cgpa"] * 4
    + data["ssc_percentage"] * 0.10
    + data["hsc_percentage"] * 0.10
    + data["internships"] * 4
    + data["projects"] * 2
    + data["certifications"]
    + data["aptitude_score"] * 0.20
    + data["communication_score"] * 2
    + data["technical_score"] * 0.25
    - data["backlogs"] * 5
    + rng.normal(0, 12, n)
)

data["placed"] = (score >= 100).astype(int)

data.to_csv("placement_data.csv", index=False)

print("Dataset generated successfully!")
print("Total records:", len(data))
print(data["placed"].value_counts())
print(data.head())
