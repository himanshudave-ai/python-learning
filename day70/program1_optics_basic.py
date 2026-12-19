
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import OPTICS

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Apply OPTICS Clustering
model = OPTICS(
    min_samples=10,
    xi=0.05,
    min_cluster_size=0.05
)

labels = model.fit_predict(X)

# STEP 3: Identify Clusters
clusters = set(labels)
number_of_clusters = len(clusters) - (1 if -1 in clusters else 0)
noise_points = np.sum(labels == -1)

# STEP 4: Display Results
print("OPTICS CLUSTERING RESULTS")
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

print("\nOPTICS Clustering Completed Successfully!")
