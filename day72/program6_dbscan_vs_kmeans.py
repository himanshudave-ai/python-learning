
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN, KMeans

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.7,
    random_state=42
)

# STEP 2: Apply DBSCAN
dbscan = DBSCAN(
    eps=0.8,
    min_samples=10
)

dbscan_labels = dbscan.fit_predict(X)

# STEP 3: Apply K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# STEP 4: Count Clusters and Noise
dbscan_clusters = len(set(dbscan_labels)) - (
    1 if -1 in dbscan_labels else 0
)

dbscan_noise = np.sum(dbscan_labels == -1)

kmeans_clusters = len(set(kmeans_labels))

print("DBSCAN vs K-MEANS COMPARISON")
print("----------------------------")

print("\nDBSCAN Results")
print("Number of Clusters:", dbscan_clusters)
print("Noise Points:", dbscan_noise)

print("\nK-Means Results")
print("Number of Clusters:", kmeans_clusters)
print("Noise Points: 0 (K-Means assigns every point to a cluster)")

# STEP 5: Visualize Both Algorithms
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# DBSCAN Visualization
axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=dbscan_labels,
    cmap="rainbow",
    s=40,
    edgecolors="black"
)

axes[0].set_title("DBSCAN Clustering")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

# K-Means Visualization
axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="rainbow",
    s=40,
    edgecolors="black"
)

axes[1].scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    c="black",
    marker="X",
    s=200,
    label="Cluster Centers"
)

axes[1].set_title("K-Means Clustering")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].legend()
axes[1].grid(True)

plt.suptitle("DBSCAN vs K-Means Clustering", fontsize=16)
plt.tight_layout()
plt.show()

print("\nClustering Comparison Completed Successfully!")
