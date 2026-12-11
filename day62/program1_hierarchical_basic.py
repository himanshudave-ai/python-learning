
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Create Hierarchical Clustering Model
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

# STEP 3: Train Model and Predict Clusters
labels = model.fit_predict(X)

# STEP 4: Display Results
print("HIERARCHICAL CLUSTERING RESULTS")
print("--------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(np.unique(labels)))

for cluster in np.unique(labels):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nHierarchical Clustering Completed!")
