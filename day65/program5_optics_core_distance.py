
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

# STEP 2: Apply OPTICS
model = OPTICS(
    min_samples=5,
    max_eps=np.inf,
    cluster_method="xi"
)

model.fit(X)

# STEP 3: Get Core Distance
core_distance = model.core_distances_[model.ordering_]

# Replace infinite values for visualization
core_distance_plot = np.where(
    np.isinf(core_distance),
    np.nan,
    core_distance
)

# STEP 4: Plot Core Distance
plt.figure(figsize=(12, 6))

plt.plot(
    range(len(core_distance_plot)),
    core_distance_plot,
    color="green",
    linewidth=1.5
)

plt.title("OPTICS Core Distance Analysis")
plt.xlabel("Ordered Data Points")
plt.ylabel("Core Distance")
plt.grid(True)

plt.tight_layout()
plt.show()

# STEP 5: Display Results
print("OPTICS CORE DISTANCE ANALYSIS")
print("-----------------------------")
print("Total Data Points:", len(X))
print("Core Distance Values:", len(core_distance))

valid_distances = core_distance[np.isfinite(core_distance)]

print("Finite Core Distances:", len(valid_distances))
print("Average Core Distance:", round(np.mean(valid_distances), 4))

print("\nCore Distance Analysis Completed Successfully!")
