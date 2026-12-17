
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Create GMM Model
model = GaussianMixture(
    n_components=4,
    random_state=42
)

# STEP 3: Train Model
model.fit(X)

# STEP 4: Predict Clusters
labels = model.predict(X)

# STEP 5: Display Results
clusters = set(labels)

print("GMM CLUSTERING RESULTS")
print("----------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nGMM Clustering Completed Successfully!")
