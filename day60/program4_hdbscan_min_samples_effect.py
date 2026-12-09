
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

# Step 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Scale Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Test Different Min Samples
sample_values = [1, 5, 10, 20]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

print("HDBSCAN MIN SAMPLES EFFECT")
print("--------------------------")

for ax, sample_value in zip(axes, sample_values):

    model = hdbscan.HDBSCAN(
        min_cluster_size=10,
        min_samples=sample_value
    )

    labels = model.fit_predict(X_scaled)

    cluster_count = len(set(labels)) - (1 if -1 in labels else 0)
    noise_count = np.sum(labels == -1)

    print(
        f"Min Samples = {sample_value} | "
        f"Clusters = {cluster_count} | "
        f"Noise = {noise_count}"
    )

    ax.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=labels,
        cmap="viridis",
        s=35
    )

    ax.set_title(
        f"Min Samples = {sample_value}\n"
        f"Clusters = {cluster_count}, Noise = {noise_count}"
    )

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

plt.suptitle("Effect of Min Samples on HDBSCAN")
plt.tight_layout()
plt.show()

print("\nMIN SAMPLES ANALYSIS COMPLETED!")
