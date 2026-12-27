import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering

# Step 1: Generate sample data
X, y = make_blobs(
    n_samples=200,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# Step 2: Define distance metrics
metrics = ["euclidean", "manhattan", "cosine"]

# Step 3: Create subplots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, metric in zip(axes, metrics):

    # Step 4: Apply clustering
    model = AgglomerativeClustering(
        n_clusters=4,
        metric=metric,
        linkage="average"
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

    ax.set_title(f"Metric = {metric}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Comparison of Distance Metrics in Agglomerative Clustering")
plt.tight_layout()
plt.show()

print("Distance Metric Comparison Completed Successfully!")