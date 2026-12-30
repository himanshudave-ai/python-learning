
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score,
    confusion_matrix
)

# STEP 1: Generate Dataset
X_normal, true_clusters = make_blobs(
    n_samples=600,
    centers=4,
    cluster_std=0.65,
    random_state=42
)

# STEP 2: Add Artificial Outliers
rng = np.random.default_rng(42)

X_outliers = rng.uniform(
    low=-12,
    high=12,
    size=(30, 2)
)

X = np.vstack([X_normal, X_outliers])

true_outlier_labels = np.concatenate([
    np.zeros(len(X_normal), dtype=int),
    np.ones(len(X_outliers), dtype=int)
])

# STEP 3: Train BIRCH
start_time = time.time()

model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

model.fit(X_normal)

training_time = time.time() - start_time

cluster_labels = model.predict(X_normal)
all_cluster_labels = model.predict(X)

# STEP 4: Evaluate Clustering
ari = adjusted_rand_score(
    true_clusters,
    cluster_labels
)

silhouette = silhouette_score(
    X_normal,
    cluster_labels
)

# STEP 5: Detect Outliers
cf_centers = model.subcluster_centers_

distances = np.linalg.norm(
    X[:, np.newaxis, :] -
    cf_centers[np.newaxis, :, :],
    axis=2
)

nearest_distances = np.min(distances, axis=1)

outlier_threshold = np.percentile(
    nearest_distances[:len(X_normal)],
    99
)

predicted_outliers = (
    nearest_distances > outlier_threshold
).astype(int)

# STEP 6: Outlier Evaluation
matrix = confusion_matrix(
    true_outlier_labels,
    predicted_outliers,
    labels=[0, 1]
)

tn, fp, fn, tp = matrix.ravel()

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

# STEP 7: Display Results
print("COMPLETE BIRCH CLUSTERING PROJECT")
print("----------------------------------")

print("Total Data Points:", len(X))
print("Normal Data Points:", len(X_normal))
print("Artificial Outliers:", len(X_outliers))

print("\nCLUSTERING RESULTS")
print("------------------")
print("Number of Clusters:", len(np.unique(cluster_labels)))
print("CF Subclusters:", len(model.subcluster_centers_))
print("Adjusted Rand Index:", round(ari, 4))
print("Silhouette Score:", round(silhouette, 4))
print("Training Time:", round(training_time, 5), "seconds")

print("\nOUTLIER DETECTION RESULTS")
print("-------------------------")
print("Detection Threshold:", round(outlier_threshold, 4))
print("Detected Outliers:", int(predicted_outliers.sum()))
print("Actual Outliers:", len(X_outliers))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))

print("\nCONFUSION MATRIX")
print(matrix)

# STEP 8: Visualize Project
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# Original Dataset
axes[0].scatter(
    X_normal[:, 0],
    X_normal[:, 1],
    c=true_clusters,
    cmap="viridis",
    s=25
)

axes[0].scatter(
    X_outliers[:, 0],
    X_outliers[:, 1],
    c="red",
    marker="x",
    s=45,
    label="Artificial Outliers"
)

axes[0].set_title("Original Dataset")
axes[0].legend()
axes[0].grid(True)

# BIRCH Clustering
axes[1].scatter(
    X_normal[:, 0],
    X_normal[:, 1],
    c=cluster_labels,
    cmap="viridis",
    s=25
)

axes[1].scatter(
    model.subcluster_centers_[:, 0],
    model.subcluster_centers_[:, 1],
    marker="X",
    c="red",
    s=100,
    label="CF Subcluster Centers"
)

axes[1].set_title("BIRCH Clustering")
axes[1].legend()
axes[1].grid(True)

# Outlier Detection
normal_mask = predicted_outliers == 0
outlier_mask = predicted_outliers == 1

axes[2].scatter(
    X[normal_mask, 0],
    X[normal_mask, 1],
    c="blue",
    s=25,
    label="Predicted Normal"
)

axes[2].scatter(
    X[outlier_mask, 0],
    X[outlier_mask, 1],
    c="red",
    marker="x",
    s=45,
    label="Predicted Outlier"
)

axes[2].set_title("Outlier Detection")
axes[2].legend()
axes[2].grid(True)

plt.suptitle("Complete BIRCH Clustering Project")
plt.tight_layout()
plt.show()

print("\nComplete BIRCH Project Executed Successfully!")
