import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

if not os.path.exists("outputs"):
    os.makedirs("outputs")

df = pd.read_csv("outputs/cleaned_iris.csv")

# Scatter
sns.scatterplot(x='sepal_length', y='sepal_width', hue='species', data=df)
plt.savefig("outputs/scatter.png")
plt.show()

# Bar
df.groupby('species')['petal_length'].mean().plot(kind='bar')
plt.savefig("outputs/bar.png")
plt.show()