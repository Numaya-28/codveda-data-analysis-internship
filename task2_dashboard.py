# File: level3/task2_dashboard_matplotlib.py

import os
import pandas as pd
import matplotlib.pyplot as plt

# ✅ Current working directory
cwd = os.getcwd()
print("Current working directory:", cwd)

# ✅ Load dataset
data_path = os.path.join("datasets", "customer_churn.csv")
df = pd.read_csv(data_path)
print("Dataset Loaded:")
print(df.head())

# -----------------------------
# 1️⃣ Churn distribution
# -----------------------------
plt.figure(figsize=(6,4))
df['Churn'].value_counts().plot(kind='bar', color=['green','red'])
plt.title('Churn Distribution')
plt.xlabel('Churn')
plt.ylabel('Count')
plt.show()

# -----------------------------
# 2️⃣ Account length by churn
# -----------------------------
plt.figure(figsize=(8,4))
for churn_value in df['Churn'].unique():
    subset = df[df['Churn'] == churn_value]
    plt.hist(subset['Account length'], alpha=0.6, label=f'Churn={churn_value}')
plt.title('Account Length Distribution by Churn')
plt.xlabel('Account Length')
plt.ylabel('Count')
plt.legend()
plt.show()

# -----------------------------
# 3️⃣ Total day charge vs Total eve charge by churn
# -----------------------------
plt.figure(figsize=(6,6))
for churn_value in df['Churn'].unique():
    subset = df[df['Churn'] == churn_value]
    plt.scatter(subset['Total day charge'], subset['Total eve charge'],
                label=f'Churn={churn_value}', alpha=0.6)
plt.title('Total Day Charge vs Total Evening Charge by Churn')
plt.xlabel('Total Day Charge')
plt.ylabel('Total Eve Charge')
plt.legend()
plt.show()