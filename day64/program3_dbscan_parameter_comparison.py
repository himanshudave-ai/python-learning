
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
import numpy as np

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Parameter Combinations
parameters = [
    (0.1, 5),
    (0.2, 5),
    (0.3, 5),
    (0.2, 10)
]

# STEP 3: Create Subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

# STEP 4: Apply DBSCAN with Different Parameters
for ax, (eps, min_samples) in zip(axes, parameters):

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    labels = model.fit_predict(X)

    clusters = len(set(labels) - {-1})
    noise_points = np.sum(labels == -1)

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=30
    )

    ax.set_title(
        f"eps={eps}, min_samples={min_samples}\n"
        f"Clusters={clusters}, Noise={noise_points}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of DBSCAN Parameters")
plt.tight_layout()
plt.show()

print("DBSCAN Parameter Comparison Completed!")
