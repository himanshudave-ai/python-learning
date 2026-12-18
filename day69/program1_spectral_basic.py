
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import SpectralClustering

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Create Spectral Clustering Model
model = SpectralClustering(
    n_clusters=4,
    affinity="nearest_neighbors",
    n_neighbors=10,
    assign_labels="kmeans",
    random_state=42
)

# STEP 3: Fit Model and Predict Clusters
labels = model.fit_predict(X)

# STEP 4: Display Results
clusters = set(labels)

print("SPECTRAL CLUSTERING RESULTS")
print("---------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nSpectral Clustering Completed Successfully!")
