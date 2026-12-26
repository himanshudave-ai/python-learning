
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Define min_samples Values
min_samples_values = [3, 5, 10, 20]

# STEP 4: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, min_samples in zip(
    axes.flatten(), min_samples_values
):

    model = DBSCAN(
        eps=0.3,
        min_samples=min_samples
    )

    clusters = model.fit_predict(X_scaled)

    n_clusters = len(set(clusters)) - (
        1 if -1 in clusters else 0
    )

    noise_points = list(clusters).count(-1)

    ax.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=clusters,
        cmap="viridis",
        s=25,
        edgecolors="black"
    )

    ax.set_title(
        f"min_samples = {min_samples}\n"
        f"Clusters = {n_clusters}, Noise = {noise_points}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle(
    "Effect of min_samples on DBSCAN Clustering",
    fontsize=16
)

plt.tight_layout()
plt.show()

print("DBSCAN min_samples Comparison Completed!")
