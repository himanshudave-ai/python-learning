
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Calculate K-Distance
min_samples = 10

neighbors = NearestNeighbors(
    n_neighbors=min_samples
)

neighbors.fit(X_scaled)

distances, indices = neighbors.kneighbors(X_scaled)

k_distances = np.sort(distances[:, -1])

# STEP 4: Apply DBSCAN
eps_value = 0.35

model = DBSCAN(
    eps=eps_value,
    min_samples=min_samples
)

labels = model.fit_predict(X_scaled)

# STEP 5: Identify Core, Border and Noise Points
core_indices = model.core_sample_indices_

core_mask = np.zeros(len(X_scaled), dtype=bool)
core_mask[core_indices] = True

noise_mask = labels == -1
border_mask = (~core_mask) & (~noise_mask)

# STEP 6: Count Clusters and Noise
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = np.sum(noise_mask)

# STEP 7: Create Visualizations
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# K-Distance Graph
axes[0].plot(k_distances, color="blue")
axes[0].axhline(
    y=eps_value,
    color="red",
    linestyle="--",
    label=f"eps = {eps_value}"
)
axes[0].set_title("K-Distance Graph")
axes[0].set_xlabel("Sorted Data Points")
axes[0].set_ylabel("10th Neighbor Distance")
axes[0].legend()
axes[0].grid(True)

# DBSCAN Clusters
axes[1].scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=35
)
axes[1].set_title("DBSCAN Clustering")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

# Core, Border and Noise Points
axes[2].scatter(
    X_scaled[core_mask, 0],
    X_scaled[core_mask, 1],
    c="green",
    label="Core Points",
    s=30
)

axes[2].scatter(
    X_scaled[border_mask, 0],
    X_scaled[border_mask, 1],
    c="blue",
    label="Border Points",
    s=30
)

axes[2].scatter(
    X_scaled[noise_mask, 0],
    X_scaled[noise_mask, 1],
    c="red",
    label="Noise Points",
    s=30
)

axes[2].set_title("Core, Border and Noise")
axes[2].set_xlabel("Feature 1")
axes[2].set_ylabel("Feature 2")
axes[2].legend()
axes[2].grid(True)

plt.suptitle("Complete DBSCAN Clustering Project")
plt.tight_layout()
plt.show()

# STEP 8: Display Project Results
print("\nCOMPLETE DBSCAN PROJECT RESULTS")
print("--------------------------------")
print("Total Data Points:", len(X_scaled))
print("Epsilon Value:", eps_value)
print("Minimum Samples:", min_samples)
print("Number of Clusters:", n_clusters)
print("Core Points:", np.sum(core_mask))
print("Border Points:", np.sum(border_mask))
print("Noise Points:", n_noise)

print("\nDBSCAN Project Completed Successfully!")
