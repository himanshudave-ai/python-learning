
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Step 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.2,
    random_state=42
)

# Step 2: Train K-Means Model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# Step 3: Train GMM Model
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

gmm_labels = gmm.fit_predict(X)

# Step 4: Calculate Silhouette Scores
kmeans_score = silhouette_score(X, kmeans_labels)
gmm_score = silhouette_score(X, gmm_labels)

# Step 5: Display Results
print("K-MEANS VS GMM COMPARISON")
print("------------------------")

print("K-Means Silhouette Score:",
      round(kmeans_score, 3))

print("GMM Silhouette Score:",
      round(gmm_score, 3))

# Step 6: Visualize Both Algorithms
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=40
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.subplot(1, 2, 2)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=gmm_labels,
    cmap="viridis",
    s=40
)

plt.title("GMM Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.suptitle("K-Means vs GMM Clustering")
plt.tight_layout()
plt.show()

# Step 7: Final Comparison
print("\nCOMPARISON COMPLETED!")
