
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Set min_samples
min_samples = 10

# STEP 4: Calculate Nearest Neighbors
neighbors = NearestNeighbors(
    n_neighbors=min_samples
)

neighbors.fit(X_scaled)

distances, indices = neighbors.kneighbors(X_scaled)

# STEP 5: Extract Distance to Kth Neighbor
k_distances = distances[:, -1]

# STEP 6: Sort Distances
k_distances = np.sort(k_distances)

# STEP 7: Plot K-Distance Graph
plt.figure(figsize=(10, 6))

plt.plot(
    k_distances,
    color="blue",
    linewidth=2
)

plt.title("DBSCAN K-Distance Graph")
plt.xlabel("Data Points (Sorted)")
plt.ylabel("Distance to 10th Nearest Neighbor")

plt.grid(True)
plt.show()

# STEP 8: Display Information
print("DBSCAN Parameter Optimization")
print("------------------------------")
print("Total Data Points:", len(X_scaled))
print("min_samples:", min_samples)
print("Minimum Distance:", round(k_distances[0], 4))
print("Maximum Distance:", round(k_distances[-1], 4))

print("\nK-Distance Analysis Completed!")
