
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Different Parameters
settings = [
    (5, 5),
    (10, 5),
    (15, 5),
    (10, 10)
]

# STEP 3: Create Subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (min_size, min_samples) in zip(axes.flatten(), settings):

    # Apply HDBSCAN
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_size,
        min_samples=min_samples
    )

    labels = model.fit_predict(X)

    # Identify Noise Points
    noise_mask = labels == -1
    cluster_mask = labels != -1

    # Plot Clusters
    ax.scatter(
        X[cluster_mask, 0],
        X[cluster_mask, 1],
        c=labels[cluster_mask],
        cmap="viridis",
        edgecolors="black"
    )

    # Plot Noise
    ax.scatter(
        X[noise_mask, 0],
        X[noise_mask, 1],
        color="red",
        marker="x",
        label="Noise"
    )

    # Calculate Results
    clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_points = np.sum(noise_mask)

    ax.set_title(
        f"min_cluster_size={min_size}, min_samples={min_samples}\n"
        f"Clusters={clusters}, Noise={noise_points}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of HDBSCAN Parameters")
plt.tight_layout()
plt.show()

print("HDBSCAN Parameter Comparison Completed!")
