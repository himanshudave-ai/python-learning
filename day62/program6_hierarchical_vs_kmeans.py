
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.2,
    random_state=42
)

# STEP 2: Apply K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# STEP 3: Apply Hierarchical Clustering
hierarchical = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

hierarchical_labels = hierarchical.fit_predict(X)

# STEP 4: Calculate Silhouette Scores
kmeans_score = silhouette_score(X, kmeans_labels)

hierarchical_score = silhouette_score(
    X,
    hierarchical_labels
)

# STEP 5: Display Results
print("CLUSTERING ALGORITHM COMPARISON")
print("--------------------------------")

print("K-Means Silhouette Score:", round(kmeans_score, 3))

print(
    "Hierarchical Silhouette Score:",
    round(hierarchical_score, 3)
)

# STEP 6: Visualize Both Algorithms
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=35
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.subplot(1, 2, 2)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=hierarchical_labels,
    cmap="viridis",
    s=35
)

plt.title("Hierarchical Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.suptitle("K-Means vs Hierarchical Clustering")
plt.tight_layout()
plt.show()

# STEP 7: Final Summary
print("\nCOMPARISON COMPLETED SUCCESSFULLY!")
