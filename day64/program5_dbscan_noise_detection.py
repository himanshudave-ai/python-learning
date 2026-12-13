
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply DBSCAN
model = DBSCAN(
    eps=0.1,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Separate Noise and Cluster Points
noise_mask = labels == -1
cluster_mask = labels != -1

noise_points = X[noise_mask]
cluster_points = X[cluster_mask]

# STEP 4: Visualize Results
plt.figure(figsize=(9, 6))

plt.scatter(
    cluster_points[:, 0],
    cluster_points[:, 1],
    c=labels[cluster_mask],
    cmap="viridis",
    s=35,
    label="Cluster Points"
)

plt.scatter(
    noise_points[:, 0],
    noise_points[:, 1],
    color="red",
    marker="x",
    s=70,
    label="Noise Points"
)

plt.title("DBSCAN Noise Detection")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 5: Display Statistics
print("DBSCAN NOISE DETECTION")
print("----------------------")
print("Total Data Points:", len(X))
print("Cluster Points:", len(cluster_points))
print("Noise Points:", len(noise_points))
print("Noise Percentage:",
      round(len(noise_points) / len(X) * 100, 2), "%")

print("\nNoise Detection Completed Successfully!")
