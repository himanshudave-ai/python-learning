import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import dendrogram, linkage

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=50,
    centers=4,
    cluster_std=0.7,
    random_state=42
)

# STEP 2: Perform Hierarchical Linkage
linked = linkage(X, method="ward")

# STEP 3: Plot Dendrogram
plt.figure(figsize=(12, 6))

dendrogram(
    linked,
    orientation="top",
    distance_sort="descending",
    show_leaf_counts=True
)

plt.title("Agglomerative Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.grid(axis="y")

plt.tight_layout()
plt.show()

print("Dendrogram Generated Successfully!")