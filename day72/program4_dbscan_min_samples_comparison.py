
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.6,
    random_state=42
)

# STEP 2: Define min_samples Values
min_samples_values = [3, 5, 10, 15, 20]

eps_value = 0.8

# STEP 3: Create Visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

# STEP 4: Apply DBSCAN
for i, min_samples in enumerate(min_samples_values):

    model = DBSCAN(
        eps=eps_value,
        min_samples=min_samples
    )

    labels = model.fit_predict(X)

    clusters = set(labels)
    noise_points = np.sum(labels == -1)
    number_of_clusters = len(clusters) - (1 if -1 in clusters else 0)

    # STEP 5: Plot Clusters
    axes[i].scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="rainbow",
        s=40,
        edgecolors="black"
    )

    axes[i].set_title(
        f"min_samples = {min_samples}\n"
        f"Clusters = {number_of_clusters}, Noise = {noise_points}"
    )

    axes[i].set_xlabel("Feature 1")
    axes[i].set_ylabel("Feature 2")
    axes[i].grid(True)

# STEP 6: Remove Empty Subplot
fig.delaxes(axes[5])

plt.suptitle(
    "Effect of min_samples on DBSCAN Clustering",
    fontsize=16
)

plt.tight_layout()
plt.show()

print("DBSCAN min_samples Comparison Completed!")
