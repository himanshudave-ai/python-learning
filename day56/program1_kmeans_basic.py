
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Generate Sample Dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Apply K-Means Clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans.fit(X)

# Get Cluster Labels
labels = kmeans.labels_

# Get Cluster Centers
centers = kmeans.cluster_centers_

# Display Results
print("K-MEANS CLUSTERING")
print("------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))

print("\nCluster Centers:")
print(centers)

# Visualize Clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

plt.title("Basic K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nK-Means Clustering Completed Successfully!")
