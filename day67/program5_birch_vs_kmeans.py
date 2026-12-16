
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import Birch, KMeans
from sklearn.metrics import silhouette_score

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Apply BIRCH
birch = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

birch_labels = birch.fit_predict(X)

# STEP 3: Apply K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# STEP 4: Calculate Silhouette Scores
birch_score = silhouette_score(X, birch_labels)
kmeans_score = silhouette_score(X, kmeans_labels)

# STEP 5: Visualize Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(
    X[:, 0], X[:, 1],
    c=birch_labels,
    cmap="viridis",
    s=40,
    edgecolors="black"
)

axes[0].set_title(
    f"BIRCH\nSilhouette Score = {birch_score:.3f}"
)

axes[1].scatter(
    X[:, 0], X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=40,
    edgecolors="black"
)

axes[1].set_title(
    f"K-Means\nSilhouette Score = {kmeans_score:.3f}"
)

for ax in axes:
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("BIRCH vs K-Means Clustering")
plt.tight_layout()
plt.show()

# STEP 6: Display Results
print("BIRCH VS K-MEANS COMPARISON")
print("---------------------------")
print("BIRCH Silhouette Score:", round(birch_score, 3))
print("K-Means Silhouette Score:", round(kmeans_score, 3))

print("\nClustering Comparison Completed Successfully!")
