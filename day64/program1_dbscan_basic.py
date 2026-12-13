import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply DBSCAN
model = DBSCAN(
    eps=0.2,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Display Results
print("DBSCAN CLUSTERING RESULTS")
print("-------------------------")

print("Total Data Points:", len(X))

clusters = set(labels) - {-1}
print("Number of Clusters:", len(clusters))

noise_points = np.sum(labels == -1)
print("Noise Points:", noise_points)

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nDBSCAN Clustering Completed!")