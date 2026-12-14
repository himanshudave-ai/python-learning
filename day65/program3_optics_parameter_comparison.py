
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Parameter Combinations
settings = [
    (5, np.inf),
    (10, np.inf),
    (15, np.inf),
    (5, 0.5)
]

# STEP 3: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (min_samples, max_eps) in zip(axes.flatten(), settings):

    model = OPTICS(
        min_samples=min_samples,
        max_eps=max_eps,
        cluster_method="xi"
    )

    labels = model.fit_predict(X)

    clusters = set(labels) - {-1}
    noise = labels == -1

    ax.scatter(
        X[~noise, 0],
        X[~noise, 1],
        c=labels[~noise],
        cmap="viridis",
        s=30
    )

    ax.scatter(
        X[noise, 0],
        X[noise, 1],
        color="red",
        marker="x",
        s=40,
        label="Noise"
    )

    ax.set_title(
        f"min_samples={min_samples}, max_eps={max_eps}\n"
        f"Clusters={len(clusters)}, Noise={np.sum(noise)}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of OPTICS Parameters")
plt.tight_layout()
plt.show()

print("OPTICS Parameter Comparison Completed!")
