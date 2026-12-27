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

# Step 2: Different cluster counts
cluster_counts = [2, 3, 4, 5]

# Step 3: Create subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, count in zip(axes.flatten(), cluster_counts):

    # Step 4: Apply clustering
    model = AgglomerativeClustering(
        n_clusters=count,
        linkage="ward"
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

    ax.set_title(f"Number of Clusters = {count}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of Number of Clusters on Agglomerative Clustering")
plt.tight_layout()
plt.show()

print("Cluster Count Comparison Completed Successfully!")