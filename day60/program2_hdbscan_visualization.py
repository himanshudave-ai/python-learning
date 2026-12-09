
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

# Step 3: Apply HDBSCAN
model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

labels = model.fit_predict(X_scaled)

# Step 4: Identify Core and Noise Points
noise_mask = labels == -1
cluster_mask = labels != -1

print("HDBSCAN VISUALIZATION")
print("---------------------")
print("Total Points:", len(X))
print("Cluster Points:", np.sum(cluster_mask))
print("Noise Points:", np.sum(noise_mask))

# Step 5: Plot Core Cluster Points
plt.figure(figsize=(9, 6))

plt.scatter(
    X_scaled[cluster_mask, 0],
    X_scaled[cluster_mask, 1],
    c=labels[cluster_mask],
    cmap="viridis",
    s=50,
    label="Cluster Points"
)

# Step 6: Plot Noise Points
plt.scatter(
    X_scaled[noise_mask, 0],
    X_scaled[noise_mask, 1],
    color="red",
    marker="x",
    s=100,
    label="Noise Points"
)

plt.title("HDBSCAN - Clusters and Noise Points")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nHDBSCAN VISUALIZATION COMPLETED!")
