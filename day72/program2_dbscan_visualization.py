
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Apply DBSCAN
model = DBSCAN(
    eps=0.8,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Identify Clusters and Noise
clusters = sorted(set(labels) - {-1})
noise_mask = labels == -1

print("DBSCAN VISUALIZATION RESULTS")
print("----------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))
print("Noise Points:", np.sum(noise_mask))

# STEP 4: Create Visualization
plt.figure(figsize=(10, 7))

# Plot each cluster separately
for cluster in clusters:
    cluster_mask = labels == cluster

    plt.scatter(
        X[cluster_mask, 0],
        X[cluster_mask, 1],
        label=f"Cluster {cluster}",
        edgecolors="black",
        s=50
    )

# Plot noise points
plt.scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    color="red",
    marker="x",
    s=100,
    label="Noise"
)

# STEP 5: Add Labels and Title
plt.title("DBSCAN Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

print("\nDBSCAN Visualization Completed Successfully!")
