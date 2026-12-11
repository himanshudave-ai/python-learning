
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, fcluster

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.2,
    random_state=42
)

# STEP 2: Define Distance Metrics
metrics = ["euclidean", "cityblock", "cosine"]

# STEP 3: Create Visualization
plt.figure(figsize=(15, 5))

# STEP 4: Apply Each Distance Metric
for i, metric in enumerate(metrics):

    linked = linkage(
        X,
        method="average",
        metric=metric
    )

    # STEP 5: Identify Clusters
    labels = fcluster(
        linked,
        t=3,
        criterion="maxclust"
    )

    # STEP 6: Plot Clusters
    plt.subplot(1, 3, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35
    )

    plt.title(f"{metric.capitalize()} Distance")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

    print(
        f"{metric.capitalize()} Distance: "
        f"{len(np.unique(labels))} clusters"
    )

# STEP 7: Display Results
plt.suptitle("Effect of Distance Metrics on Hierarchical Clustering")
plt.tight_layout()
plt.show()

print("\nDistance Metric Comparison Completed!")
