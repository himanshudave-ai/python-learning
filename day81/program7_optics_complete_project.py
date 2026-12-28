
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=400,
    noise=0.08,
    random_state=42
)

# STEP 2: Create OPTICS Model
model = OPTICS(
    min_samples=5,
    max_eps=np.inf,
    xi=0.05,
    min_cluster_size=0.05,
    cluster_method="xi"
)

# STEP 3: Fit Model and Extract Clusters
labels = model.fit_predict(X)

clusters = set(labels) - {-1}
noise_mask = labels == -1

number_of_clusters = len(clusters)
noise_points = np.sum(noise_mask)

# STEP 4: Calculate Evaluation Metrics
noise_percentage = (noise_points / len(X)) * 100

valid_mask = ~noise_mask
valid_labels = labels[valid_mask]

if len(set(valid_labels)) >= 2:
    silhouette = silhouette_score(
        X[valid_mask],
        valid_labels
    )
else:
    silhouette = None

# STEP 5: Extract Reachability Information
ordering = model.ordering_
ordered_reachability = model.reachability_[ordering]
ordered_labels = labels[ordering]

finite_values = ordered_reachability[
    np.isfinite(ordered_reachability)
]

# STEP 6: Print Project Results
print("COMPLETE OPTICS CLUSTERING PROJECT")
print("----------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", number_of_clusters)
print("Noise Points:", noise_points)
print("Noise Percentage:", round(noise_percentage, 2), "%")

if silhouette is not None:
    print("Silhouette Score:", round(silhouette, 4))
else:
    print("Silhouette Score: Not Available")

print("\nCluster-wise Data Points:")

for cluster_id in sorted(clusters):
    count = np.sum(labels == cluster_id)
    print(f"Cluster {cluster_id}: {count} points")

print("\nReachability Analysis:")

print("Finite Reachability Values:", len(finite_values))

if len(finite_values) > 0:
    print(
        "Average Reachability:",
        round(finite_values.mean(), 4)
    )

    print(
        "Maximum Reachability:",
        round(finite_values.max(), 4)
    )

# STEP 7: Visualize Final Clusters
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=35,
    edgecolors="black",
    linewidths=0.3
)

axes[0].set_title("OPTICS Final Clustering")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

# STEP 8: Plot Reachability Diagram
for cluster_id in sorted(clusters):
    mask = ordered_labels == cluster_id

    axes[1].scatter(
        np.where(mask)[0],
        ordered_reachability[mask],
        s=12,
        label=f"Cluster {cluster_id}"
    )

noise_order_mask = ordered_labels == -1

axes[1].scatter(
    np.where(noise_order_mask)[0],
    ordered_reachability[noise_order_mask],
    color="black",
    marker="x",
    s=20,
    label="Noise"
)

axes[1].set_title("OPTICS Reachability Diagram")
axes[1].set_xlabel("OPTICS Ordering")
axes[1].set_ylabel("Reachability Distance")
axes[1].grid(True)
axes[1].legend(fontsize=7)

plt.suptitle("Complete OPTICS Clustering Project")
plt.tight_layout()
plt.show()

print("\nComplete OPTICS Project Executed Successfully!")
