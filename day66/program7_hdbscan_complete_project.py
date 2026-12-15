
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply HDBSCAN
model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Extract Model Information
probabilities = model.probabilities_
outlier_scores = model.outlier_scores_
persistence = model.cluster_persistence_

clusters = set(labels) - {-1}
noise_points = np.sum(labels == -1)

# STEP 4: Calculate Silhouette Score
valid_mask = labels != -1
valid_labels = labels[valid_mask]

if len(set(valid_labels)) > 1:
    score = silhouette_score(
        X[valid_mask],
        valid_labels
    )
else:
    score = None

# STEP 5: Display Project Summary
print("COMPLETE HDBSCAN CLUSTERING PROJECT")
print("-----------------------------------")

print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))
print("Noise Points:", noise_points)

print("Average Membership Probability:",
      round(np.mean(probabilities), 3))

print("Average Outlier Score:",
      round(np.mean(outlier_scores), 3))

if score is not None:
    print("Silhouette Score:", round(score, 3))
else:
    print("Silhouette Score: Not Available")

print("\nCLUSTER PERSISTENCE")

for i, value in enumerate(persistence):
    print(f"Cluster {i}: {value:.3f}")

# STEP 6: Identify Potential Outliers
threshold = np.percentile(outlier_scores, 95)
outliers = outlier_scores >= threshold

print("\nPotential Outliers:", np.sum(outliers))

# STEP 7: Create Visualizations
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Plot 1: Cluster Visualization
axes[0, 0].scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    edgecolors="black"
)

axes[0, 0].set_title("HDBSCAN Clustering")

# Plot 2: Membership Probability
scatter = axes[0, 1].scatter(
    X[:, 0],
    X[:, 1],
    c=probabilities,
    cmap="viridis",
    edgecolors="black"
)

axes[0, 1].set_title("Membership Probability")
fig.colorbar(scatter, ax=axes[0, 1])

# Plot 3: Outlier Detection
axes[1, 0].scatter(
    X[~outliers, 0],
    X[~outliers, 1],
    color="blue",
    label="Normal Points"
)

axes[1, 0].scatter(
    X[outliers, 0],
    X[outliers, 1],
    color="red",
    marker="x",
    label="Potential Outliers"
)

axes[1, 0].set_title("Outlier Detection")
axes[1, 0].legend()

# Plot 4: Cluster Persistence
axes[1, 1].bar(
    range(len(persistence)),
    persistence
)

axes[1, 1].set_title("Cluster Persistence")
axes[1, 1].set_xlabel("Cluster")
axes[1, 1].set_ylabel("Persistence Score")

# STEP 8: Final Display
for ax in axes.flatten():
    ax.grid(True)
    if ax != axes[0, 1]:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")

plt.suptitle("Complete HDBSCAN Clustering Project")
plt.tight_layout()
plt.show()

print("\nHDBSCAN PROJECT COMPLETED SUCCESSFULLY!")
