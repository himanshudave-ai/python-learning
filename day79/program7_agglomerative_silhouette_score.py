
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Test Different Cluster Counts
cluster_counts = [2, 3, 4, 5, 6, 7]

scores = []

print("AGGLOMERATIVE CLUSTERING EVALUATION")
print("-----------------------------------")

for k in cluster_counts:

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    scores.append(score)

    print(f"Clusters: {k}, Silhouette Score: {score:.4f}")

# STEP 3: Find Best Cluster Count
best_index = scores.index(max(scores))
best_k = cluster_counts[best_index]
best_score = scores[best_index]

print("\nBEST CLUSTERING RESULT")
print("----------------------")
print("Best Number of Clusters:", best_k)
print("Best Silhouette Score:", round(best_score, 4))

# STEP 4: Plot Silhouette Scores
plt.figure(figsize=(9, 5))

plt.plot(
    cluster_counts,
    scores,
    marker="o",
    linewidth=2
)

plt.title("Silhouette Score Evaluation")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.xticks(cluster_counts)
plt.grid(True)

plt.tight_layout()
plt.show()

# STEP 5: Visualize Best Clustering
final_model = AgglomerativeClustering(
    n_clusters=best_k,
    linkage="ward"
)

final_labels = final_model.fit_predict(X)

plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=final_labels,
    cmap="viridis",
    s=45,
    edgecolors="black"
)

plt.title(f"Best Agglomerative Clustering: {best_k} Clusters")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.tight_layout()
plt.show()

print("\nClustering Evaluation Completed Successfully!")
