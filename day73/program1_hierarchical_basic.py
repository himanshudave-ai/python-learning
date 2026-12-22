
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Apply Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward"
)

labels = model.fit_predict(X)

# STEP 3: Display Results
clusters = set(labels)

print("HIERARCHICAL CLUSTERING RESULTS")
print("--------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nHierarchical Clustering Completed Successfully!")
