
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    confusion_matrix
)

# STEP 1: Generate Dataset
X, true_labels = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

print("SPECTRAL CLUSTERING PROJECT")
print("=" * 40)
print("Total Data Points:", len(X))
print("Number of Features:", X.shape[1])

# STEP 2: Create Spectral Clustering Model
model = SpectralClustering(
    n_clusters=2,
    affinity="rbf",
    gamma=15,
    assign_labels="kmeans",
    random_state=42
)

# STEP 3: Train Model and Predict Clusters
predicted_labels = model.fit_predict(X)

# STEP 4: Evaluate Model
silhouette = silhouette_score(X, predicted_labels)

ari = adjusted_rand_score(
    true_labels,
    predicted_labels
)

cm = confusion_matrix(
    true_labels,
    predicted_labels
)

# STEP 5: Display Clustering Results
print("\nCLUSTERING RESULTS")
print("-" * 40)

print("Number of Clusters:", len(np.unique(predicted_labels)))

for cluster in np.unique(predicted_labels):

    count = np.sum(predicted_labels == cluster)

    print(f"Cluster {cluster}: {count} samples")

# STEP 6: Display Evaluation Metrics
print("\nMODEL EVALUATION")
print("-" * 40)

print("Silhouette Score:", round(silhouette, 3))
print("Adjusted Rand Index:", round(ari, 3))

print("\nConfusion Matrix:")
print(cm)

# STEP 7: Visualize Actual and Predicted Clusters
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=true_labels,
    cmap="viridis",
    s=35,
    edgecolors="black"
)

plt.title("Actual Clusters")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.subplot(1, 2, 2)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=predicted_labels,
    cmap="viridis",
    s=35,
    edgecolors="black"
)

plt.title("Spectral Clustering Results")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.suptitle("Complete Spectral Clustering Project")
plt.tight_layout()
plt.show()

# STEP 8: Final Project Summary
print("\nPROJECT SUMMARY")
print("-" * 40)

print("Algorithm: Spectral Clustering")
print("Affinity: RBF")
print("Gamma: 15")
print("Total Data Points:", len(X))
print("Detected Clusters:", len(np.unique(predicted_labels)))
print("Silhouette Score:", round(silhouette, 3))
print("Adjusted Rand Index:", round(ari, 3))

print("\nSPECTRAL CLUSTERING PROJECT COMPLETED SUCCESSFULLY!")
