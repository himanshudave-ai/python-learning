
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply DBSCAN
dbscan = DBSCAN(
    eps=0.2,
    min_samples=5
)

dbscan_labels = dbscan.fit_predict(X)

# STEP 3: Apply K-Means
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# STEP 4: Calculate Silhouette Scores
dbscan_score = silhouette_score(X, dbscan_labels)
kmeans_score = silhouette_score(X, kmeans_labels)

# STEP 5: Create Comparison Plots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=dbscan_labels,
    cmap="viridis",
    s=35
)
axes[0].set_title(
    f"DBSCAN\nSilhouette Score = {dbscan_score:.3f}"
)
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=35
)
axes[1].set_title(
    f"K-Means\nSilhouette Score = {kmeans_score:.3f}"
)
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("DBSCAN vs K-Means Clustering")
plt.tight_layout()
plt.show()

# STEP 6: Display Comparison
print("CLUSTERING ALGORITHM COMPARISON")
print("--------------------------------")
print("DBSCAN Silhouette Score:", round(dbscan_score, 3))
print("K-Means Silhouette Score:", round(kmeans_score, 3))

print("\nDBSCAN Clusters:", len(set(dbscan_labels) - {-1}))
print("DBSCAN Noise Points:", sum(dbscan_labels == -1))

print("\nComparison Completed Successfully!")
