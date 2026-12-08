
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# Step 1: Create Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Define Xi Values
xi_values = [0.01, 0.03, 0.05, 0.10]

# Step 3: Create Subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

print("EFFECT OF XI ON OPTICS CLUSTERING")
print("----------------------------------")

for ax, xi_value in zip(axes.ravel(), xi_values):

    # Apply OPTICS
    model = OPTICS(
        min_samples=10,
        xi=xi_value,
        min_cluster_size=0.05
    )

    labels = model.fit_predict(X)

    # Count Clusters and Noise
    clusters = set(labels)
    n_clusters = len(clusters) - (-1 in clusters)
    noise_count = sum(labels == -1)

    print(
        f"Xi: {xi_value}, "
        f"Clusters: {n_clusters}, "
        f"Noise: {noise_count}"
    )

    # Visualize Clusters
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30
    )

    ax.set_title(
        f"Xi = {xi_value}\n"
        f"Clusters = {n_clusters}, Noise = {noise_count}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of Xi Parameter on OPTICS Clustering")
plt.tight_layout()
plt.show()
