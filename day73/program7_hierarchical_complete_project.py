
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import cdist

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Apply Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)

labels = model.fit_predict(X)

# STEP 3: Calculate Cluster Centers
cluster_centers = []

for cluster in sorted(set(labels)):
    center = X[labels == cluster].mean(axis=0)
    cluster_centers.append(center)

cluster_centers = np.array(cluster_centers)

# STEP 4: Display Results
print("HIERARCHICAL CLUSTERING PROJECT")
print("--------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))

for cluster in sorted(set(labels)):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nCluster Centers:")
for i, center in enumerate(cluster_centers):
    print(f"Cluster {i}: {center}")

# STEP 5: Predict New Data Points
new_points = np.array([
    [-8.5, 7.0],
    [-2.5, 9.0],
    [4.8, 2.0],
    [-7.0, -7.0],
    [0.0, 0.0]
])

distances = cdist(new_points, cluster_centers)
predictions = np.argmin(distances, axis=1)

print("\nNEW DATA POINT PREDICTIONS")
print("--------------------------")

for point, prediction in zip(new_points, predictions):
    print(
        f"Point {point} --> "
        f"Nearest Cluster {prediction}"
    )

# STEP 6: Create Complete Visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Hierarchical Clustering
scatter = axes[0, 0].scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=30,
    edgecolors="black"
)

axes[0, 0].scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    color="red",
    marker="X",
    s=250,
    label="Cluster Centers"
)

axes[0, 0].set_title("Hierarchical Clustering")
axes[0, 0].set_xlabel("Feature 1")
axes[0, 0].set_ylabel("Feature 2")
axes[0, 0].legend()
axes[0, 0].grid(True)

# Plot 2: Cluster Distribution
unique_clusters, counts = np.unique(labels, return_counts=True)

axes[0, 1].bar(unique_clusters, counts)
axes[0, 1].set_title("Cluster Distribution")
axes[0, 1].set_xlabel("Cluster")
axes[0, 1].set_ylabel("Number of Samples")
axes[0, 1].grid(axis="y")

# Plot 3: Dendrogram
sample_linkage = linkage(X[:50], method="ward")

dendrogram(
    sample_linkage,
    ax=axes[1, 0],
    no_labels=True
)

axes[1, 0].set_title("Hierarchical Clustering Dendrogram")
axes[1, 0].set_xlabel("Data Points")
axes[1, 0].set_ylabel("Distance")

# Plot 4: New Data Point Prediction
axes[1, 1].scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    alpha=0.35,
    s=25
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

for i, point in enumerate(new_points):
    axes[1, 1].annotate(
        f"C{predictions[i]}",
        (point[0], point[1]),
        xytext=(5, 5),
        textcoords="offset points"
    )

axes[1, 1].set_title("New Data Point Classification")
axes[1, 1].set_xlabel("Feature 1")
axes[1, 1].set_ylabel("Feature 2")
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.suptitle(
    "Complete Hierarchical Clustering Project",
    fontsize=16
)

plt.tight_layout()
plt.show()

print("\nComplete Hierarchical Clustering Project Finished Successfully!")
