
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.2,
    random_state=42
)

print("HIERARCHICAL CLUSTERING PROJECT")
print("--------------------------------")
print("Total Data Points:", len(X))

# STEP 2: Scale Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Create Dendrogram
linked = linkage(X_scaled, method="ward")

plt.figure(figsize=(12, 6))

dendrogram(
    linked,
    truncate_mode="lastp",
    p=30
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.grid(True)
plt.show()

# STEP 4: Apply Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

labels = model.fit_predict(X_scaled)

# STEP 5: Calculate Cluster Information
cluster_count = len(np.unique(labels))
score = silhouette_score(X_scaled, labels)

print("\nCLUSTERING RESULTS")
print("------------------")
print("Number of Clusters:", cluster_count)

for cluster in np.unique(labels):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("Silhouette Score:", round(score, 3))

# STEP 6: Visualize Clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=40
)

plt.title("Complete Hierarchical Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()

# STEP 7: Final Summary
print("\nPROJECT SUMMARY")
print("----------------")
print("Algorithm: Agglomerative Clustering")
print("Linkage Method: Ward")
print("Total Data Points:", len(X_scaled))
print("Detected Clusters:", cluster_count)
print("Silhouette Score:", round(score, 3))
print("Project Status: Successfully Completed!")

print("\nHIERARCHICAL CLUSTERING PROJECT COMPLETED!")
