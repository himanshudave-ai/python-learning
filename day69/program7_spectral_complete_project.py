
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics import pairwise_distances_argmin

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Apply Spectral Clustering
spectral = SpectralClustering(
    n_clusters=4,
    affinity="nearest_neighbors",
    n_neighbors=10,
    random_state=42
)

spectral_labels = spectral.fit_predict(X)

# STEP 3: Apply K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# STEP 4: Calculate Performance Scores
spectral_score = silhouette_score(X, spectral_labels)
kmeans_score = silhouette_score(X, kmeans_labels)

# STEP 5: Calculate Cluster Distribution
clusters, counts = np.unique(
    spectral_labels,
    return_counts=True
)

# STEP 6: Calculate Spectral Cluster Centroids
centroids = np.array([
    X[spectral_labels == cluster].mean(axis=0)
    for cluster in clusters
])

# STEP 7: Predict New Data Points
new_points = np.array([
    [-8.0, 7.0],
    [-2.5, 9.0],
    [4.8, 2.0],
    [-7.0, -7.0],
    [0.0, 0.0]
])

predictions = pairwise_distances_argmin(
    new_points,
    centroids
)

# STEP 8: Display Project Results
print("SPECTRAL CLUSTERING PROJECT SUMMARY")
print("-----------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))

for cluster, count in zip(clusters, counts):
    print(f"Cluster {cluster}: {count} samples")

print("\nSpectral Silhouette Score:", round(spectral_score, 3))
print("K-Means Silhouette Score:", round(kmeans_score, 3))

print("\nNEW DATA PREDICTIONS")
for point, cluster in zip(new_points, predictions):
    print(f"Point {point} -> Cluster {cluster}")

# STEP 9: Create Complete Visualization
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Plot 1: Spectral Clustering
axes[0, 0].scatter(
    X[:, 0], X[:, 1],
    c=spectral_labels,
    cmap="viridis",
    s=35,
    edgecolors="black"
)
axes[0, 0].set_title("Spectral Clustering")

# Plot 2: Cluster Distribution
axes[0, 1].bar(
    clusters.astype(str),
    counts
)
axes[0, 1].set_title("Cluster Distribution")
axes[0, 1].set_xlabel("Cluster")
axes[0, 1].set_ylabel("Number of Samples")

# Plot 3: K-Means Clustering
axes[1, 0].scatter(
    X[:, 0], X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=35,
    edgecolors="black"
)
axes[1, 0].set_title("K-Means Clustering")

# Plot 4: New Data Prediction
axes[1, 1].scatter(
    X[:, 0], X[:, 1],
    c=spectral_labels,
    cmap="viridis",
    s=25,
    alpha=0.5
)

axes[1, 1].scatter(
    new_points[:, 0],
    new_points[:, 1],
    color="red",
    marker="*",
    s=250,
    edgecolors="black",
    label="New Data Points"
)

axes[1, 1].set_title("New Data Prediction")
axes[1, 1].legend()

for ax in axes.flat:
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle(
    "Complete Spectral Clustering Project",
    fontsize=15
)

plt.tight_layout()
plt.show()

print("\nSPECTRAL CLUSTERING PROJECT COMPLETED SUCCESSFULLY!")
