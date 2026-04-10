# Level 2 - Task 1: Regression Analysis (FINAL FIX)

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Ensure outputs folder exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# ✅ FIX: use sep="\s+" instead of delim_whitespace
df = pd.read_csv("datasets/house_prices.csv", sep="\s+", header=None)

print("Correctly Loaded Data:")
print(df.head())
print("\nShape:", df.shape)

# Split features and target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Performance:")
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))