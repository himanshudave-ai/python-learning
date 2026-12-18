
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import SpectralClustering
from sklearn.metrics import pairwise_distances_argmin

# STEP 1: Generate Training Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Apply Spectral Clustering
model = SpectralClustering(
    n_clusters=4,
    affinity="nearest_neighbors",
    n_neighbors=10,
    random_state=42
)

labels = model.fit_predict(X)

# STEP 3: Calculate Cluster Centroids
centroids = np.array([
    X[labels == cluster].mean(axis=0)
    for cluster in range(4)
])

# STEP 4: Create New Data Points
new_points = np.array([
    [-8.0, 7.0],
    [-2.5, 9.0],
    [4.8, 2.0],
    [-7.0, -7.0],
    [0.0, 0.0]
])

# STEP 5: Predict Nearest Cluster
predicted_clusters = pairwise_distances_argmin(
    new_points,
    centroids
)

# STEP 6: Display Results
print("SPECTRAL CLUSTER PREDICTION")
print("---------------------------")

for point, cluster in zip(new_points, predicted_clusters):
    print(f"Point {point} belongs to Cluster {cluster}")

# STEP 7: Visualize Results
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    s=35,
    edgecolors="black",
    label="Training Data"
)

plt.scatter(
    new_points[:, 0],
    new_points[:, 1],
    marker="*",
    color="red",
    s=250,
    edgecolors="black",
    label="New Data Points"
)

plt.title("Spectral Clustering - New Data Prediction")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nPrediction Completed Successfully!")
