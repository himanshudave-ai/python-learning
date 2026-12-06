
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage

# Step 1: Load Dataset
iris = load_iris()
X = iris.data

# Step 2: Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("HIERARCHICAL CLUSTERING PROJECT")
print("--------------------------------")
print("Dataset:", iris.DESCR.splitlines()[0])
print("Original Data Shape:", X.shape)

# Step 3: Create Dendrogram
linked = linkage(X_scaled, method="ward")

plt.figure(figsize=(10, 5))

dendrogram(
    linked,
    truncate_mode="lastp",
    p=30
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points / Clusters")
plt.ylabel("Euclidean Distance")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# Step 4: Find Best Cluster Count
best_k = 2
best_score = -1

print("\nSILHOUETTE SCORE ANALYSIS")
print("------------------------")

for k in range(2, 11):

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    print(f"K = {k}, Score = {score:.4f}")

    if score > best_score:
        best_score = score
        best_k = k

# Step 5: Final Clustering
final_model = AgglomerativeClustering(
    n_clusters=best_k,
    linkage="ward"
)

final_labels = final_model.fit_predict(X_scaled)

# Step 6: Display Final Results
print("\nFINAL CLUSTERING RESULTS")
print("------------------------")
print("Optimal Number of Clusters:", best_k)
print("Best Silhouette Score:", round(best_score, 4))

for cluster in range(best_k):
    count = sum(final_labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# Step 7: Visualize Final Clusters
plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=final_labels,
    cmap="viridis",
    s=50
)

plt.title("Final Hierarchical Clustering - Iris Dataset")
plt.xlabel("Scaled Sepal Length")
plt.ylabel("Scaled Sepal Width")
plt.colorbar(scatter, label="Cluster")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nHierarchical Clustering Project Completed Successfully!")
