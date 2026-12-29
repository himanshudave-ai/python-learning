
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

# STEP 1: Generate a Non-Linear Dataset
X, true_labels = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Create Spectral Clustering Model
model = SpectralClustering(
    n_clusters=2,
    affinity="nearest_neighbors",
    n_neighbors=10,
    assign_labels="kmeans",
    random_state=42
)

# STEP 3: Fit Model and Predict Clusters
predicted_labels = model.fit_predict(X)

# STEP 4: Evaluate Clustering
ari_score = adjusted_rand_score(
    true_labels,
    predicted_labels
)

silhouette = silhouette_score(
    X,
    predicted_labels
)

number_of_clusters = len(set(predicted_labels))

# STEP 5: Display Results
print("BASIC SPECTRAL CLUSTERING RESULTS")
print("--------------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", number_of_clusters)
print("Adjusted Rand Index:", round(ari_score, 4))
print("Silhouette Score:", round(silhouette, 4))

# STEP 6: Visualize Original and Predicted Clusters
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(
    X[:, 0],
    X[:, 1],
    c=true_labels,
    cmap="viridis",
    s=35,
    edgecolors="black",
    linewidths=0.3
)

axes[0].set_title("Original Dataset Labels")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

axes[1].scatter(
    X[:, 0],
    X[:, 1],
    c=predicted_labels,
    cmap="viridis",
    s=35,
    edgecolors="black",
    linewidths=0.3
)

axes[1].set_title("Spectral Clustering Results")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("Basic Spectral Clustering")
plt.tight_layout()
plt.show()

print("\nSpectral Clustering Completed Successfully!")
