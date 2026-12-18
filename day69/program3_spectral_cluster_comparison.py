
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

# STEP 2: Define Cluster Values
cluster_values = [2, 3, 4, 5]

# STEP 3: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for ax, n in zip(axes.flatten(), cluster_values):

    model = SpectralClustering(
        n_clusters=n,
        affinity="nearest_neighbors",
        n_neighbors=10,
        assign_labels="kmeans",
        random_state=42
    )

    labels = model.fit_predict(X)

    # STEP 4: Display Cluster Results
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    ax.set_title(f"Number of Clusters = {n}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of Number of Clusters in Spectral Clustering")
plt.tight_layout()
plt.show()

print("Spectral Cluster Comparison Completed Successfully!")
