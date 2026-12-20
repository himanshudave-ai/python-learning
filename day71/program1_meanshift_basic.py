
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import MeanShift

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Create Mean Shift Model
model = MeanShift(
    bandwidth=2.0
)

# STEP 3: Train Model
labels = model.fit_predict(X)

# STEP 4: Get Cluster Information
clusters = set(labels)
cluster_centers = model.cluster_centers_

# STEP 5: Display Results
print("MEAN SHIFT CLUSTERING RESULTS")
print("-----------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))
print("Cluster Centers:", len(cluster_centers))

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nMean Shift Clustering Completed Successfully!")
