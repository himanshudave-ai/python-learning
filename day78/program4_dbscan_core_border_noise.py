
import matplotlib.pyplot as plt
import numpy as np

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

# STEP 3: Apply DBSCAN
model = DBSCAN(
    eps=0.3,
    min_samples=10
)

labels = model.fit_predict(X_scaled)

# STEP 4: Identify Core Points
core_indices = model.core_sample_indices_

core_mask = np.zeros(len(X_scaled), dtype=bool)
core_mask[core_indices] = True

# STEP 5: Identify Noise Points
noise_mask = labels == -1

# STEP 6: Identify Border Points
border_mask = (~core_mask) & (~noise_mask)

# STEP 7: Display Different Point Types
plt.figure(figsize=(10, 7))

plt.scatter(
    X_scaled[core_mask, 0],
    X_scaled[core_mask, 1],
    c="green",
    label="Core Points",
    s=40
)

plt.scatter(
    X_scaled[border_mask, 0],
    X_scaled[border_mask, 1],
    c="blue",
    label="Border Points",
    s=40
)

plt.scatter(
    X_scaled[noise_mask, 0],
    X_scaled[noise_mask, 1],
    c="red",
    label="Noise Points",
    s=40
)

plt.title("DBSCAN: Core, Border and Noise Points")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

# STEP 8: Print Results
print("DBSCAN Point Classification")
print("----------------------------")
print("Core Points:", np.sum(core_mask))
print("Border Points:", np.sum(border_mask))
print("Noise Points:", np.sum(noise_mask))
print("Total Points:", len(X_scaled))
