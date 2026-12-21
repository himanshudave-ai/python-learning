
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Apply DBSCAN
model = DBSCAN(
    eps=0.8,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Extract Cluster Information
clusters = set(labels)

number_of_clusters = len(clusters) - (1 if -1 in clusters else 0)
noise_points = np.sum(labels == -1)

# STEP 4: Display Results
print("DBSCAN CLUSTERING RESULTS")
print("-------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", number_of_clusters)
print("Noise Points:", noise_points)

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)

    if cluster == -1:
        print(f"Noise Points: {count}")
    else:
        print(f"Cluster {cluster}: {count} samples")

print("\nDBSCAN Clustering Completed Successfully!")
