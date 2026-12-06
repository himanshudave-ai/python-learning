
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Generate Sample Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# Calculate Silhouette Score
scores = []

for k in range(2, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    score = silhouette_score(X, labels)

    scores.append(score)

    print("K =", k, "| Silhouette Score =", round(score, 4))

# Find Best K
best_k = range(2, 11)[scores.index(max(scores))]

print("\nBest Number of Clusters:", best_k)
print("Best Silhouette Score:", round(max(scores), 4))

# Plot Results
plt.figure(figsize=(9, 6))

plt.plot(
    range(2, 11),
    scores,
    marker="o"
)

plt.title("Silhouette Score Analysis")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(range(2, 11))
plt.grid(True)

plt.show()

print("\nSilhouette Analysis Completed!")
