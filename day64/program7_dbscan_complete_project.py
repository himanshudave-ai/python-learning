
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, actual_labels = make_moons(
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

# STEP 3: Calculate Cluster Statistics
unique_labels = set(labels)
clusters = unique_labels - {-1}

cluster_count = len(clusters)
noise_count = np.sum(labels == -1)
core_count = len(model.core_sample_indices_)

# STEP 4: Calculate Evaluation Score
if cluster_count >= 2:
    valid_mask = labels != -1
    score = silhouette_score(
        X[valid_mask],
        labels[valid_mask]
    )
else:
    score = None

# STEP 5: Display Project Results
print("DBSCAN CLUSTERING PROJECT")
print("-------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", cluster_count)
print("Core Samples:", core_count)
print("Noise Points:", noise_count)
print("Border Samples:", len(X) - core_count - noise_count)

if score is not None:
    print("Silhouette Score:", round(score, 3))
else:
    print("Silhouette Score: Not Available")

for cluster in sorted(clusters):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# STEP 6: Visualize Actual and Predicted Clusters
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=actual_labels,
    cmap="viridis",
    s=35
)

axes[0].set_title("Actual Clusters")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

scatter = axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=35
)

axes[1].set_title("DBSCAN Clustering Results")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("Complete DBSCAN Clustering Project")
plt.tight_layout()
plt.show()

# STEP 7: Final Summary
print("\nPROJECT SUMMARY")
print("----------------")
print("Algorithm: DBSCAN")
print("Epsilon:", model.eps)
print("Minimum Samples:", model.min_samples)
print("Detected Clusters:", cluster_count)
print("Project Status: Successfully Completed!")

print("\nDBSCAN PROJECT COMPLETED SUCCESSFULLY!")
