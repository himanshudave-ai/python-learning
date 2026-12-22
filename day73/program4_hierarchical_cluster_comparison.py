
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Define Cluster Numbers
cluster_values = [2, 3, 4, 5]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# STEP 3: Apply Hierarchical Clustering
for ax, k in zip(axes.flatten(), cluster_values):

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = model.fit_predict(X)

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    ax.set_title(f"Number of Clusters = {k}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

    print(f"\nClusters = {k}")
    for cluster in sorted(set(labels)):
        count = sum(labels == cluster)
        print(f"Cluster {cluster}: {count} samples")

# STEP 4: Display Comparison
plt.suptitle("Effect of Number of Clusters on Hierarchical Clustering")
plt.tight_layout()
plt.show()

print("\nCluster Comparison Completed Successfully!")
