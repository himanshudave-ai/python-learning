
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

model.fit(X)

# STEP 3: Get Reachability Information
ordering = model.ordering_
reachability = model.reachability_[ordering]
labels = model.labels_[ordering]

# STEP 4: Plot Reachability Distance
plt.figure(figsize=(12, 6))

for cluster in sorted(set(labels)):
    mask = labels == cluster

    if cluster == -1:
        plt.scatter(
            np.where(mask)[0],
            reachability[mask],
            c="black",
            marker="x",
            label="Noise"
        )
    else:
        plt.scatter(
            np.where(mask)[0],
            reachability[mask],
            label=f"Cluster {cluster}"
        )

# STEP 5: Add Labels
plt.title("OPTICS Reachability Plot")
plt.xlabel("Point Ordering")
plt.ylabel("Reachability Distance")
plt.legend()
plt.grid(True)

# STEP 6: Display Plot
plt.show()
