
import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply OPTICS
model = OPTICS(
    min_samples=5,
    max_eps=np.inf,
    cluster_method="xi"
)

labels = model.fit_predict(X)

# STEP 3: Display Results
clusters = set(labels) - {-1}
noise_points = np.sum(labels == -1)

print("OPTICS CLUSTERING RESULTS")
print("-------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))
print("Noise Points:", noise_points)

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nOPTICS Clustering Completed Successfully!")
