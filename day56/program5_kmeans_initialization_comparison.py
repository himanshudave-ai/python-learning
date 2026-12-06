
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# K-Means with Random Initialization
kmeans_random = KMeans(
    n_clusters=4,
    init="random",
    n_init=10,
    random_state=42
)

labels_random = kmeans_random.fit_predict(X)

# K-Means with K-Means++ Initialization
kmeans_plus = KMeans(
    n_clusters=4,
    init="k-means++",
    n_init=10,
    random_state=42
)

labels_plus = kmeans_plus.fit_predict(X)

# Display Results
print("K-MEANS INITIALIZATION COMPARISON")
print("---------------------------------")

print("Random Inertia:", round(kmeans_random.inertia_, 2))
print("K-Means++ Inertia:", round(kmeans_plus.inertia_, 2))

print("\nRandom Iterations:", kmeans_random.n_iter_)
print("K-Means++ Iterations:", kmeans_plus.n_iter_)

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0], X[:, 1],
    c=labels_random,
    cmap="viridis"
)

axes[0].scatter(
    kmeans_random.cluster_centers_[:, 0],
    kmeans_random.cluster_centers_[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

axes[0].set_title("Random Initialization")
axes[0].legend()

axes[1].scatter(
    X[:, 0], X[:, 1],
    c=labels_plus,
    cmap="viridis"
)

axes[1].scatter(
    kmeans_plus.cluster_centers_[:, 0],
    kmeans_plus.cluster_centers_[:, 1],
    marker="X",
    s=200,
    color="red",
    label="Centroids"
)

axes[1].set_title("K-Means++ Initialization")
axes[1].legend()

plt.tight_layout()
plt.show()

print("\nInitialization Comparison Completed!")
