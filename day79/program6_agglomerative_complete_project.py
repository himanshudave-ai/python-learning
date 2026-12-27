
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=200,
    centers=4,
    cluster_std=0.7,
    random_state=42
)

# STEP 2: Perform Agglomerative Clustering
model = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)

labels = model.fit_predict(X)

# STEP 3: Generate Dendrogram
linked = linkage(X, method="ward")

plt.figure(figsize=(12, 5))
dendrogram(linked, truncate_mode="lastp", p=30)

plt.title("Agglomerative Clustering Dendrogram")
plt.xlabel("Data Points / Merged Groups")
plt.ylabel("Euclidean Distance")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# STEP 4: Visualize Final Clusters
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50,
    edgecolors="black"
)

plt.title("Complete Agglomerative Clustering Project")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 5: Compare Different Cluster Counts
cluster_counts = [2, 3, 4, 5, 6]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for i, k in enumerate(cluster_counts):

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    predicted_labels = model.fit_predict(X)

    axes[i].scatter(
        X[:, 0],
        X[:, 1],
        c=predicted_labels,
        cmap="viridis",
        s=35
    )

    axes[i].set_title(f"Number of Clusters = {k}")
    axes[i].set_xlabel("Feature 1")
    axes[i].set_ylabel("Feature 2")
    axes[i].grid(True)

axes[5].axis("off")

plt.suptitle("Effect of Cluster Count on Agglomerative Clustering")
plt.tight_layout()
plt.show()

# STEP 6: Display Cluster Statistics
print("\nAGGLOMERATIVE CLUSTERING RESULTS")
print("--------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))

for cluster in sorted(set(labels)):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} points")

print("\nClustering Completed Successfully!")
