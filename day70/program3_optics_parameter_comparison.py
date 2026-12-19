
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import OPTICS

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Define Parameter Values
min_samples_values = [5, 10, 15, 20]

# STEP 3: Create Subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

# STEP 4: Apply OPTICS with Different Parameters
for ax, min_samples in zip(axes, min_samples_values):

    model = OPTICS(
        min_samples=min_samples,
        xi=0.05,
        min_cluster_size=0.05
    )

    labels = model.fit_predict(X)

    clusters = set(labels)

    for cluster in sorted(clusters):
        points = X[labels == cluster]

        if cluster == -1:
            ax.scatter(
                points[:, 0],
                points[:, 1],
                c="black",
                marker="x",
                label="Noise"
            )
        else:
            ax.scatter(
                points[:, 0],
                points[:, 1],
                label=f"Cluster {cluster}"
            )

    number_of_clusters = len(clusters - {-1})
    noise_points = np.sum(labels == -1)

    ax.set_title(
        f"Min Samples = {min_samples}\n"
        f"Clusters = {number_of_clusters}, Noise = {noise_points}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

# STEP 5: Display Comparison
plt.suptitle("Effect of Min Samples in OPTICS Clustering")
plt.tight_layout()
plt.show()
