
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

# STEP 2: Define Extraction Methods
methods = ["xi", "dbscan"]

# STEP 3: Create Subplots
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# STEP 4: Compare Extraction Methods
for ax, method in zip(axes, methods):

    model = OPTICS(
        min_samples=10,
        xi=0.05,
        min_cluster_size=0.05,
        cluster_method=method,
        eps=1.5
    )

    labels = model.fit_predict(X)

    clusters = set(labels) - {-1}
    noise_points = np.sum(labels == -1)

    for cluster in sorted(set(labels)):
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

    ax.set_title(
        f"Method = {method}\n"
        f"Clusters = {len(clusters)}, Noise = {noise_points}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.legend()
    ax.grid(True)

# STEP 5: Display Comparison
plt.suptitle("OPTICS Cluster Extraction Methods")
plt.tight_layout()
plt.show()
