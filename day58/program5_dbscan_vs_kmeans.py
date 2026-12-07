
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN, KMeans

# Step 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Apply K-Means
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X)

# Step 3: Apply DBSCAN
dbscan = DBSCAN(
    eps=0.2,
    min_samples=5
)

dbscan_labels = dbscan.fit_predict(X)

# Step 4: Create Comparison Plots
plt.figure(figsize=(12, 5))

# K-Means Plot
plt.subplot(1, 2, 1)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    s=30
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

# DBSCAN Plot
plt.subplot(1, 2, 2)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=dbscan_labels,
    cmap="viridis",
    s=30
)

plt.title("DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.suptitle("K-Means vs DBSCAN")
plt.tight_layout()
plt.show()

# Step 5: Display Results
kmeans_clusters = len(set(kmeans_labels))
dbscan_clusters = len(set(dbscan_labels)) - (
    1 if -1 in dbscan_labels else 0
)

dbscan_noise = list(dbscan_labels).count(-1)

print("CLUSTERING COMPARISON")
print("---------------------")
print("K-Means Clusters:", kmeans_clusters)
print("DBSCAN Clusters:", dbscan_clusters)
print("DBSCAN Noise Points:", dbscan_noise)
