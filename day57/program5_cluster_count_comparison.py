
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

# Load Iris Dataset
iris = load_iris()
X = iris.data

# Standardize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Different Cluster Counts
cluster_counts = [2, 3, 4, 5]

plt.figure(figsize=(12, 9))

for i, k in enumerate(cluster_counts, 1):

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = model.fit_predict(X_scaled)

    plt.subplot(2, 2, i)

    plt.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=labels,
        cmap="viridis",
        s=40
    )

    plt.title(f"Hierarchical Clustering - {k} Clusters")
    plt.xlabel("Scaled Sepal Length")
    plt.ylabel("Scaled Sepal Width")
    plt.grid(True)

plt.suptitle("Comparison of Different Cluster Counts")
plt.tight_layout()
plt.show()

print("Cluster Count Comparison Completed Successfully!")
