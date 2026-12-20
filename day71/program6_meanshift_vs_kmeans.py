
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift, KMeans
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Apply Mean Shift
mean_shift = MeanShift(bandwidth=2.0)
mean_shift_labels = mean_shift.fit_predict(X)

# STEP 3: Apply K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
kmeans_labels = kmeans.fit_predict(X)

# STEP 4: Calculate Silhouette Scores
mean_shift_score = silhouette_score(X, mean_shift_labels)
kmeans_score = silhouette_score(X, kmeans_labels)

# STEP 5: Display Results
print("MEAN SHIFT VS K-MEANS")
print("----------------------")

print("Mean Shift Clusters:", len(set(mean_shift_labels)))
print("K-Means Clusters:", len(set(kmeans_labels)))

print("\nMean Shift Silhouette Score:", round(mean_shift_score, 3))
print("K-Means Silhouette Score:", round(kmeans_score, 3))

# STEP 6: Visualize Comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(
    X[:, 0], X[:, 1],
    c=mean_shift_labels,
    cmap="viridis",
    edgecolors="black"
)
plt.title("Mean Shift Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(
    X[:, 0], X[:, 1],
    c=kmeans_labels,
    cmap="viridis",
    edgecolors="black"
)
plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.suptitle("Mean Shift vs K-Means Clustering")
plt.tight_layout()
plt.show()

print("\nClustering Comparison Completed Successfully!")
