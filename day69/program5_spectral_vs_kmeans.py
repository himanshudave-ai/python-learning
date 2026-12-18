
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Apply Spectral Clustering
spectral = SpectralClustering(
    n_clusters=4,
    affinity="nearest_neighbors",
    n_neighbors=10,
    random_state=42
)

spectral_labels = spectral.fit_predict(X)

# STEP 3: Apply K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# STEP 4: Calculate Silhouette Scores
spectral_score = silhouette_score(X, spectral_labels)
kmeans_score = silhouette_score(X, kmeans_labels)

# STEP 5: Visualize Results
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0], X[:, 1],
    c=spectral_labels,
    cmap="viridis",
    s=35,
    edgecolors="black"
)
axes[0].set_title(
    f"Spectral Clustering\nSilhouette Score = {spectral_score:.3f}"
)

axes[1].scatter(
    X[:, 0], X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=35,
    edgecolors="black"
)
axes[1].set_title(
    f"K-Means\nSilhouette Score = {kmeans_score:.3f}"
)

for ax in axes:
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Spectral Clustering vs K-Means")
plt.tight_layout()
plt.show()

# STEP 6: Display Results
print("CLUSTERING ALGORITHM COMPARISON")
print("--------------------------------")
print("Spectral Clustering Score:", round(spectral_score, 3))
print("K-Means Score:", round(kmeans_score, 3))

print("\nComparison Completed Successfully!")
