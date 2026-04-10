import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

if not os.path.exists("outputs"):
    os.makedirs("outputs")

# Load cleaned data
df = pd.read_csv("outputs/cleaned_iris.csv")

print(df.describe())
print(df.corr(numeric_only=True))

# Histogram
df.hist()
plt.savefig("outputs/histogram.png")
plt.show()

# Boxplot
for col in df.columns[:-1]:
    sns.boxplot(x='species', y=col, data=df)
    plt.savefig(f"outputs/boxplot_{col}.png")
    plt.show()