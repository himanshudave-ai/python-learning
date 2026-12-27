import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering

# Step 1: Generate sample data
X, y = make_blobs(
    n_samples=200,
    centers=4,
    cluster_std=0.7,
    random_state=42
)

# Step 2: Define linkage methods
linkage_methods = ["ward", "complete", "average", "single"]

# Step 3: Create subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, method in zip(axes.flatten(), linkage_methods):

    # Step 4: Apply Agglomerative Clustering
    model = AgglomerativeClustering(
        n_clusters=4,
        linkage=method
    )

    labels = model.fit_predict(X)

    # Step 5: Visualize clusters
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=40
    )

    ax.set_title(f"Linkage = {method}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Comparison of Linkage Methods")
plt.tight_layout()
plt.show()

print("Linkage Comparison Completed Successfully!")