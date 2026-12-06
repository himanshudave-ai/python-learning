
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering

# Generate Dataset
X, y = make_blobs(
    n_samples=200,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Apply Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

labels = model.fit_predict(X)

# Display Results
print("BASIC HIERARCHICAL CLUSTERING")
print("-----------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))

print("\nFirst 10 Cluster Labels:")
print(labels[:10])

# Visualize Clusters
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("Basic Hierarchical Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()

print("\nHierarchical Clustering Completed!")
