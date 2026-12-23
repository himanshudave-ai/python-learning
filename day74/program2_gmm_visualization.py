
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Apply GMM
model = GaussianMixture(
    n_components=4,
    covariance_type="full",
    random_state=42
)

model.fit(X)

# STEP 3: Predict Cluster Labels
labels = model.predict(X)

# STEP 4: Calculate Cluster Centers
centers = model.means_

# STEP 5: Create Visualization
plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=40,
    edgecolors="black",
    label="Data Points"
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    color="red",
    marker="X",
    s=250,
    label="Gaussian Centers"
)

plt.title("Gaussian Mixture Model Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

# STEP 6: Display Results
print("GMM CLUSTERING VISUALIZATION")
print("----------------------------")

print("Total Data Points:", len(X))
print("Number of Components:", model.n_components)

for cluster in np.unique(labels):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nGMM Visualization Completed Successfully!")
