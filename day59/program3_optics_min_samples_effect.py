
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# Step 1: Create Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Define Min Samples Values
min_samples_values = [5, 10, 15, 20]

# Step 3: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

print("EFFECT OF MIN SAMPLES ON OPTICS")
print("--------------------------------")

for ax, min_samples in zip(
    axes.ravel(),
    min_samples_values
):

    # Apply OPTICS
    model = OPTICS(
        min_samples=min_samples,
        xi=0.05,
        min_cluster_size=0.05
    )

    labels = model.fit_predict(X)

    # Count Clusters and Noise
    clusters = set(labels)
    n_clusters = len(clusters) - (-1 in clusters)
    noise_count = sum(labels == -1)

    print(
        f"Min Samples: {min_samples}, "
        f"Clusters: {n_clusters}, "
        f"Noise: {noise_count}"
    )

    # Plot Clusters
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30
    )

    ax.set_title(
        f"Min Samples = {min_samples}\n"
        f"Clusters = {n_clusters}, Noise = {noise_count}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of Min Samples on OPTICS Clustering")
plt.tight_layout()
plt.show()
