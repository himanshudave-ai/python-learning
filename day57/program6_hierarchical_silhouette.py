
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Load Iris Dataset
iris = load_iris()
X = iris.data

# Standardize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Test Different Cluster Counts
cluster_counts = range(2, 11)
scores = []

for k in cluster_counts:

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)
    scores.append(score)

    print(f"Clusters: {k}, Silhouette Score: {score:.4f}")

# Find Best Cluster Count
best_k = list(cluster_counts)[scores.index(max(scores))]

print("\nBest Number of Clusters:", best_k)
print("Highest Silhouette Score:", round(max(scores), 4))

# Plot Results
plt.figure(figsize=(9, 5))

plt.plot(
    list(cluster_counts),
    scores,
    marker="o"
)

plt.title("Hierarchical Clustering - Silhouette Score")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.xticks(list(cluster_counts))
plt.grid(True)

plt.show()

print("\nSilhouette Analysis Completed Successfully!")
