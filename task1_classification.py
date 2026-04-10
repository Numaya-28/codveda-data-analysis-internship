# Level 3 - Task 1: Classification
# Intern: Numaya Kurangi

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Ensure outputs folder exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# Load dataset
df = pd.read_csv("datasets/churn_train.csv")

print("Dataset Loaded:")
print(df.head())

# Convert categorical columns to numeric
df = pd.get_dummies(df, drop_first=True)

# Split features and target
X = df.drop("Churn", axis=1)   # ← FIXED COLUMN NAME
y = df["Churn"]                # ← FIXED COLUMN NAME

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))