
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import Birch
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score
)

# STEP 1: Generate Dataset
X, true_labels = make_blobs(
    n_samples=500,
    centers=4,
    cluster_std=0.75,
    random_state=42
)

# STEP 2: Create BIRCH Model
model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

# STEP 3: Fit Model and Predict
predicted_labels = model.fit_predict(X)

# STEP 4: Evaluate Clustering
ari = adjusted_rand_score(
    true_labels,
    predicted_labels
)

silhouette = silhouette_score(
    X,
    predicted_labels
)

number_of_clusters = len(set(predicted_labels))

# STEP 5: Display Results
print("BASIC BIRCH CLUSTERING RESULTS")
print("--------------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", number_of_clusters)
print("Adjusted Rand Index:", round(ari, 4))
print("Silhouette Score:", round(silhouette, 4))
print("CF Tree Branching Factor:", model.branching_factor)
print("CF Tree Threshold:", model.threshold)

# STEP 6: Visualize Results
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=true_labels,
    cmap="viridis",
    s=35,
    edgecolors="black",
    linewidths=0.3
)

axes[0].set_title("Original Dataset Labels")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=predicted_labels,
    cmap="viridis",
    s=35,
    edgecolors="black",
    linewidths=0.3
)

axes[1].set_title("BIRCH Clustering Results")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("Basic BIRCH Clustering")
plt.tight_layout()
plt.show()

print("\nBIRCH Clustering Completed Successfully!")
