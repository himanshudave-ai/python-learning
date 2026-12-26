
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

# STEP 3: Define eps Values
eps_values = [0.1, 0.2, 0.3, 0.5]

# STEP 4: Create Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, eps in zip(axes.flatten(), eps_values):

    model = DBSCAN(
        eps=eps,
        min_samples=5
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
        f"eps = {eps}\n"
        f"Clusters = {n_clusters}, Noise = {noise_points}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle(
    "Effect of eps on DBSCAN Clustering",
    fontsize=16
)

plt.tight_layout()
plt.show()

print("DBSCAN eps Comparison Completed Successfully!")
