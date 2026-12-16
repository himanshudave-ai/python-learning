
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Apply BIRCH Clustering
model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

labels = model.fit_predict(X)

# STEP 3: Calculate Cluster Statistics
clusters = sorted(set(labels))
cluster_counts = []

for cluster in clusters:
    count = np.sum(labels == cluster)
    cluster_counts.append(count)

# STEP 4: Calculate Performance
score = silhouette_score(X, labels)

# STEP 5: Create Complete Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Plot 1: BIRCH Clustering
axes[0, 0].scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    s=35,
    edgecolors="black"
)

axes[0, 0].set_title("BIRCH Clustering")
axes[0, 0].set_xlabel("Feature 1")
axes[0, 0].set_ylabel("Feature 2")
axes[0, 0].grid(True)

# Plot 2: Cluster Distribution
axes[0, 1].bar(
    [str(c) for c in clusters],
    cluster_counts
)

axes[0, 1].set_title("Cluster Distribution")
axes[0, 1].set_xlabel("Cluster")
axes[0, 1].set_ylabel("Number of Samples")
axes[0, 1].grid(axis="y")

# Plot 3: Original Dataset
axes[1, 0].scatter(
    X[:, 0], X[:, 1],
    c="blue",
    s=30
)

axes[1, 0].set_title("Original Dataset")
axes[1, 0].set_xlabel("Feature 1")
axes[1, 0].set_ylabel("Feature 2")
axes[1, 0].grid(True)

# Plot 4: Cluster Centers
axes[1, 1].scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    s=30
)

centers = model.subcluster_centers_

axes[1, 1].scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=150,
    c="red",
    edgecolors="black",
    label="Subcluster Centers"
)

axes[1, 1].set_title("BIRCH Subcluster Centers")
axes[1, 1].set_xlabel("Feature 1")
axes[1, 1].set_ylabel("Feature 2")
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.suptitle("Complete BIRCH Clustering Project")
plt.tight_layout()
plt.show()

# STEP 6: Final Project Summary
print("\nBIRCH CLUSTERING PROJECT SUMMARY")
print("--------------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))

for cluster, count in zip(clusters, cluster_counts):
    print(f"Cluster {cluster}: {count} samples")

print("Silhouette Score:", round(score, 3))
print("Threshold:", model.threshold)
print("Branching Factor:", model.branching_factor)
print("Project Status: Successfully Completed!")

print("\nBIRCH PROJECT COMPLETED SUCCESSFULLY!")
