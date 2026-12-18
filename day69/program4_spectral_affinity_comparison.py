
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import SpectralClustering

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Define Affinity Methods
affinity_methods = ["nearest_neighbors", "rbf"]

# STEP 3: Create Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, affinity in zip(axes, affinity_methods):

    model = SpectralClustering(
        n_clusters=4,
        affinity=affinity,
        n_neighbors=10,
        gamma=1.0,
        assign_labels="kmeans",
        random_state=42
    )

    labels = model.fit_predict(X)

    # STEP 4: Plot Clusters
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    ax.set_title(f"Affinity = {affinity}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Spectral Clustering Affinity Comparison")
plt.tight_layout()
plt.show()

print("Affinity Comparison Completed Successfully!")
