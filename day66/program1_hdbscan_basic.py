
import numpy as np
import hdbscan

from sklearn.datasets import make_moons

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply HDBSCAN
model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Calculate Results
clusters = set(labels) - {-1}
noise_points = np.sum(labels == -1)

print("HDBSCAN CLUSTERING RESULTS")
print("--------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))
print("Noise Points:", noise_points)

# STEP 4: Display Cluster Details
for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nHDBSCAN Clustering Completed Successfully!")
