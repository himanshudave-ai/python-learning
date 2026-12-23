
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
import numpy as np

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Apply Gaussian Mixture Model
model = GaussianMixture(
    n_components=4,
    covariance_type="full",
    random_state=42
)

model.fit(X)

# STEP 3: Predict Cluster Labels
labels = model.predict(X)

# STEP 4: Calculate Cluster Information
clusters = np.unique(labels)

print("GAUSSIAN MIXTURE MODEL RESULTS")
print("--------------------------------")

print("Total Data Points:", len(X))
print("Number of Components:", model.n_components)
print("Number of Clusters:", len(clusters))

for cluster in clusters:
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# STEP 5: Display Model Parameters
print("\nMODEL PARAMETERS")
print("----------------")

print("Means:")
print(model.means_)

print("\nCovariance Matrices:")
print(model.covariances_)

print("\nGMM Clustering Completed Successfully!")
