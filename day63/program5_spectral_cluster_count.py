
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Cluster Counts
cluster_counts = [2, 3, 4, 5]

plt.figure(figsize=(12, 9))

# STEP 3: Apply Spectral Clustering
for i, n_clusters in enumerate(cluster_counts):

    model = SpectralClustering(
        n_clusters=n_clusters,
        affinity="rbf",
        gamma=15,
        assign_labels="kmeans",
        random_state=42
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    # STEP 4: Visualize Results
    plt.subplot(2, 2, i + 1)

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black"
    )

    plt.title(
        f"Clusters = {n_clusters}\n"
        f"Silhouette Score = {score:.3f}"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)

    print(f"Number of Clusters: {n_clusters}")
    print(f"Silhouette Score: {score:.3f}")
    print("-" * 35)

# STEP 5: Display Comparison
plt.suptitle("Effect of Number of Clusters on Spectral Clustering")
plt.tight_layout()
plt.show()

print("\nCluster Count Analysis Completed Successfully!")
