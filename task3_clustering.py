# Level 2 - Task 3: Clustering (K-Means)
# Intern: Numaya Kurangi

import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure outputs folder exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# Load dataset
df = pd.read_csv("datasets/iris_dataset.csv")

print("Original Dataset:")
print(df.head())

# Select only numeric features (exclude species)
X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method to find best K
inertia = []
K_range = range(1, 10)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure()
plt.plot(K_range, inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.savefig("outputs/elbow_method.png")
plt.show()

# Apply KMeans with K=3
kmeans = KMeans(n_clusters=3, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)

print("\nClustered Data:")
print(df.head())

# Visualize clusters (2D)
plt.figure()
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=df['cluster'])
plt.title("K-Means Clustering (Iris Dataset)")
plt.xlabel("Sepal Length (scaled)")
plt.ylabel("Sepal Width (scaled)")
plt.savefig("outputs/kmeans_clusters.png")
plt.show()

print("✅ Clustering Completed Successfully!")