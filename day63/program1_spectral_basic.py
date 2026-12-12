
import numpy as np

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply Spectral Clustering
model = SpectralClustering(
    n_clusters=2,
    affinity="nearest_neighbors",
    n_neighbors=10,
    assign_labels="kmeans",
    random_state=42
)

labels = model.fit_predict(X)

# STEP 3: Display Results
print("SPECTRAL CLUSTERING RESULTS")
print("---------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(np.unique(labels)))

for cluster in np.unique(labels):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nSpectral Clustering Completed Successfully!")
