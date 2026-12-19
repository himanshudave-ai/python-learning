
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import OPTICS
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Train OPTICS Model
model = OPTICS(
    min_samples=10,
    xi=0.05,
    min_cluster_size=0.05,
    cluster_method="dbscan",
    eps=1.5
)

labels = model.fit_predict(X)

# STEP 3: Calculate Cluster Statistics
clusters = set(labels) - {-1}
noise_points = np.sum(labels == -1)

print("COMPLETE OPTICS CLUSTERING PROJECT")
print("----------------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))
print("Noise Points:", noise_points)

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# STEP 4: Calculate Silhouette Score
valid_points = labels != -1

if len(clusters) > 1:
    score = silhouette_score(
        X[valid_points],
        labels[valid_points]
    )
    print("Silhouette Score:", round(score, 3))

# STEP 5: Create Complete Visualization
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Plot 1: OPTICS Clustering
for cluster in sorted(set(labels)):
    points = X[labels == cluster]

    if cluster == -1:
        axes[0, 0].scatter(
            points[:, 0], points[:, 1],
            c="black", marker="x", label="Noise"
        )
    else:
        axes[0, 0].scatter(
            points[:, 0], points[:, 1],
            label=f"Cluster {cluster}"
        )

axes[0, 0].set_title("OPTICS Clustering")
axes[0, 0].set_xlabel("Feature 1")
axes[0, 0].set_ylabel("Feature 2")
axes[0, 0].legend()
axes[0, 0].grid(True)

# Plot 2: Reachability Plot
ordering = model.ordering_
reachability = model.reachability_[ordering]
ordered_labels = labels[ordering]

axes[0, 1].plot(
    range(len(reachability)),
    reachability,
    color="blue"
)

axes[0, 1].set_title("OPTICS Reachability Plot")
axes[0, 1].set_xlabel("Point Ordering")
axes[0, 1].set_ylabel("Reachability Distance")
axes[0, 1].grid(True)

# Plot 3: Cluster Distribution
unique_labels, counts = np.unique(
    labels, return_counts=True
)

axes[1, 0].bar(
    [str(label) for label in unique_labels],
    counts
)

axes[1, 0].set_title("Cluster Distribution")
axes[1, 0].set_xlabel("Cluster")
axes[1, 0].set_ylabel("Number of Samples")
axes[1, 0].grid(True)

# Plot 4: Noise Detection
normal = labels != -1
noise = labels == -1

axes[1, 1].scatter(
    X[normal, 0],
    X[normal, 1],
    c="green",
    label="Normal Points"
)

axes[1, 1].scatter(
    X[noise, 0],
    X[noise, 1],
    c="red",
    marker="x",
    label="Noise Points"
)

axes[1, 1].set_title("OPTICS Noise Detection")
axes[1, 1].set_xlabel("Feature 1")
axes[1, 1].set_ylabel("Feature 2")
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.suptitle("Complete OPTICS Clustering Project")
plt.tight_layout()
plt.show()

print("\nOPTICS PROJECT COMPLETED SUCCESSFULLY!")
