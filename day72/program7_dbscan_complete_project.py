
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score

# STEP 1: Generate Sample Data
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.7,
    random_state=42
)

# STEP 2: Apply DBSCAN
eps_value = 0.8
min_samples_value = 10

model = DBSCAN(
    eps=eps_value,
    min_samples=min_samples_value
)

labels = model.fit_predict(X)

# STEP 3: Calculate Cluster Information
unique_labels = set(labels)

clusters = sorted(
    label for label in unique_labels if label != -1
)

number_of_clusters = len(clusters)
noise_mask = labels == -1
noise_points = np.sum(noise_mask)

# STEP 4: Identify Core, Border and Noise Points
core_indices = model.core_sample_indices_

core_mask = np.zeros(len(X), dtype=bool)
core_mask[core_indices] = True

border_mask = (~core_mask) & (~noise_mask)

print("COMPLETE DBSCAN CLUSTERING PROJECT")
print("----------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", number_of_clusters)
print("Core Points:", np.sum(core_mask))
print("Border Points:", np.sum(border_mask))
print("Noise Points:", noise_points)

# STEP 5: Display Cluster Distribution
print("\nCLUSTER DISTRIBUTION")

for cluster in clusters:
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# STEP 6: Calculate Silhouette Score
if number_of_clusters >= 2 and number_of_clusters < len(X) - noise_points:
    score = silhouette_score(
        X[~noise_mask],
        labels[~noise_mask]
    )
    print("\nSilhouette Score:", round(score, 3))
else:
    print("\nSilhouette Score: Not available")

# STEP 7: Compare Different eps Values
eps_values = [0.3, 0.5, 0.8, 1.0, 1.5]

comparison_results = []

for eps in eps_values:

    temp_model = DBSCAN(
        eps=eps,
        min_samples=min_samples_value
    )

    temp_labels = temp_model.fit_predict(X)

    temp_clusters = len(set(temp_labels)) - (
        1 if -1 in temp_labels else 0
    )

    temp_noise = np.sum(temp_labels == -1)

    comparison_results.append(
        (eps, temp_clusters, temp_noise)
    )

print("\nEPS PARAMETER COMPARISON")
print("------------------------")

for eps, count, noise in comparison_results:
    print(
        f"eps={eps}: "
        f"Clusters={count}, Noise={noise}"
    )

# STEP 8: Prepare New Data Prediction
new_points = np.array([
    [-8.5, 7.0],
    [-2.5, 9.0],
    [4.8, 2.0],
    [-7.0, -7.0],
    [0.0, 0.0]
])

core_points = X[core_indices]
core_labels = labels[core_indices]

nearest_model = NearestNeighbors(
    n_neighbors=1
)

nearest_model.fit(core_points)

distances, indices = nearest_model.kneighbors(new_points)

print("\nNEW DATA POINT PREDICTIONS")
print("--------------------------")

for i, point in enumerate(new_points):

    nearest_distance = distances[i][0]
    nearest_index = indices[i][0]

    if nearest_distance <= eps_value:
        predicted_cluster = core_labels[nearest_index]
    else:
        predicted_cluster = -1

    if predicted_cluster == -1:
        print(f"Point {point} -> Noise / Unassigned")
    else:
        print(f"Point {point} -> Cluster {predicted_cluster}")

# STEP 9: Create Complete Visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: DBSCAN Clustering
axes[0, 0].scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="rainbow",
    s=40,
    edgecolors="black"
)

axes[0, 0].set_title("DBSCAN Clustering")
axes[0, 0].set_xlabel("Feature 1")
axes[0, 0].set_ylabel("Feature 2")
axes[0, 0].grid(True)

# Plot 2: Cluster Distribution
distribution = [
    np.sum(labels == cluster)
    for cluster in clusters
]

axes[0, 1].bar(
    clusters,
    distribution
)

axes[0, 1].set_title("Cluster Distribution")
axes[0, 1].set_xlabel("Cluster")
axes[0, 1].set_ylabel("Number of Samples")
axes[0, 1].grid(True)

# Plot 3: Core, Border and Noise Points
axes[1, 0].scatter(
    X[core_mask, 0],
    X[core_mask, 1],
    c="green",
    label="Core Points",
    s=35
)

axes[1, 0].scatter(
    X[border_mask, 0],
    X[border_mask, 1],
    c="orange",
    label="Border Points",
    s=35
)

axes[1, 0].scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    c="red",
    marker="x",
    label="Noise Points",
    s=60
)

axes[1, 0].set_title("Core, Border and Noise Analysis")
axes[1, 0].legend()
axes[1, 0].grid(True)

# Plot 4: New Data Prediction
axes[1, 1].scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="rainbow",
    s=30,
    alpha=0.5
)

axes[1, 1].scatter(
    new_points[:, 0],
    new_points[:, 1],
    c="red",
    marker="*",
    s=200,
    edgecolors="black",
    label="New Data Points"
)

axes[1, 1].set_title("New Data Point Classification")
axes[1, 1].set_xlabel("Feature 1")
axes[1, 1].set_ylabel("Feature 2")
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.suptitle(
    "Complete DBSCAN Clustering Project",
    fontsize=16
)

plt.tight_layout()
plt.show()

print("\nComplete DBSCAN Project Finished Successfully!")
