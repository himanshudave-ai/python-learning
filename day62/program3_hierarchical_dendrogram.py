
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, dendrogram

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=30,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Calculate Linkage Matrix
linked = linkage(
    X,
    method="ward"
)

# STEP 3: Create Dendrogram
plt.figure(figsize=(12, 6))

dendrogram(
    linked,
    orientation="top",
    distance_sort="descending",
    show_leaf_counts=True
)

# STEP 4: Add Graph Details
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.grid(axis="y")

# STEP 5: Display Graph
plt.tight_layout()
plt.show()

# STEP 6: Print Summary
print("DENDROGRAM ANALYSIS")
print("-------------------")
print("Total Data Points:", len(X))
print("Linkage Method: Ward")
print("Total Merging Operations:", len(linked))
print("Dendrogram Generated Successfully!")
