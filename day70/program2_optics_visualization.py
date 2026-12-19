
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

# STEP 2: Apply OPTICS
model = OPTICS(
    min_samples=10,
    xi=0.05,
    min_cluster_size=0.05
)

labels = model.fit_predict(X)

# STEP 3: Identify Clusters
clusters = set(labels)

# STEP 4: Visualize Clusters
plt.figure(figsize=(10, 7))

for cluster in sorted(clusters):
    points = X[labels == cluster]

    if cluster == -1:
        plt.scatter(
            points[:, 0],
            points[:, 1],
            c="black",
            marker="x",
            label="Noise"
        )
    else:
        plt.scatter(
            points[:, 0],
            points[:, 1],
            label=f"Cluster {cluster}",
            edgecolors="black"
        )

# STEP 5: Add Labels
plt.title("OPTICS Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

# STEP 6: Display Plot
plt.show()
