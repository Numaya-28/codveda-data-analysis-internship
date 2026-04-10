import pandas as pd
import os

# Ensure outputs folder exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")

print("Current working directory:", os.getcwd())
print("Datasets:", os.listdir("datasets"))

# Load dataset
df = pd.read_csv("datasets/iris_dataset.csv")

# Cleaning
df = df.dropna()
df = df.drop_duplicates()
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# Save
df.to_csv("outputs/cleaned_iris.csv", index=False)

print("✅ Cleaned file saved!")