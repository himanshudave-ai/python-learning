
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Apply Mean Shift Clustering
model = MeanShift(bandwidth=2.0)
labels = model.fit_predict(X)

# STEP 3: Extract Cluster Information
clusters = sorted(set(labels))
cluster_centers = model.cluster_centers_
number_of_clusters = len(clusters)

# STEP 4: Calculate Silhouette Score
score = silhouette_score(X, labels)

# STEP 5: Display Results
print("COMPLETE MEAN SHIFT CLUSTERING PROJECT")
print("--------------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", number_of_clusters)
print("Number of Cluster Centers:", len(cluster_centers))
print("Silhouette Score:", round(score, 3))

print("\nCLUSTER DISTRIBUTION")

for cluster in clusters:
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# STEP 6: Predict New Data Points
new_points = np.array([
    [-8, 7],
    [-2.5, 9],
    [4.8, 2],
    [-7, -7],
    [0, 0]
])

predicted_labels = model.predict(new_points)

print("\nNEW DATA PREDICTIONS")

for point, cluster in zip(new_points, predicted_labels):
    print(f"Point {point} -> Cluster {cluster}")

# STEP 7: Create Complete Visualization
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Plot 1: Mean Shift Clustering
axes[0, 0].scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    edgecolors="black"
)

axes[0, 0].scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    marker="X",
    s=250,
    c="red",
    edgecolors="black",
    label="Cluster Centers"
)

axes[0, 0].set_title("Mean Shift Clustering")
axes[0, 0].legend()
axes[0, 0].grid(True)

# Plot 2: Cluster Distribution
counts = [np.sum(labels == c) for c in clusters]

axes[0, 1].bar(
    [str(c) for c in clusters],
    counts
)

axes[0, 1].set_title("Cluster Distribution")
axes[0, 1].set_xlabel("Cluster")
axes[0, 1].set_ylabel("Number of Samples")
axes[0, 1].grid(axis="y")

# Plot 3: Cluster Centers
axes[1, 0].scatter(
    X[:, 0], X[:, 1],
    c="lightgray",
    edgecolors="black",
    alpha=0.5
)

axes[1, 0].scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    c="red",
    marker="X",
    s=250,
    label="Cluster Centers"
)

axes[1, 0].set_title("Cluster Center Analysis")
axes[1, 0].legend()
axes[1, 0].grid(True)

# Plot 4: New Data Prediction
axes[1, 1].scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    alpha=0.4,
    label="Training Data"
)

axes[1, 1].scatter(
    new_points[:, 0],
    new_points[:, 1],
    c="red",
    marker="*",
    s=250,
    edgecolors="black",
    label="New Data Points"
)

axes[1, 1].set_title("New Data Prediction")
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.suptitle("Complete Mean Shift Clustering Project")
plt.tight_layout()
plt.show()

print("\nMean Shift Clustering Project Completed Successfully!")
