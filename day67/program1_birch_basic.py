
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import Birch

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Apply BIRCH Clustering
model = Birch(
    threshold=0.5,
    branching_factor=50,
    n_clusters=4
)

labels = model.fit_predict(X)

# STEP 3: Display Results
clusters = set(labels)

print("BIRCH CLUSTERING RESULTS")
print("------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))

# STEP 4: Display Cluster Details
for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nBIRCH Clustering Completed Successfully!")
