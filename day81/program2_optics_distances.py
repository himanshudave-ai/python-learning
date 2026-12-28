
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=250,
    noise=0.08,
    random_state=42
)

# STEP 2: Create and Fit OPTICS Model
model = OPTICS(
    min_samples=5,
    xi=0.05,
    min_cluster_size=0.05
)

model.fit(X)

# STEP 3: Extract OPTICS Distances
core_distances = model.core_distances_
reachability = model.reachability_
ordering = model.ordering_

# STEP 4: Display Distance Information
print("OPTICS DISTANCE ANALYSIS")
print("------------------------")
print("Total Data Points:", len(X))
print("Finite Core Distances:", np.isfinite(core_distances).sum())
print("Finite Reachability Distances:", np.isfinite(reachability).sum())

print("\nFirst 10 Core Distances:")
print(core_distances[:10])

print("\nFirst 10 Reachability Distances:")
print(reachability[:10])

# STEP 5: Plot Core Distances
plt.figure(figsize=(10, 5))
plt.plot(
    np.arange(len(core_distances)),
    core_distances,
    marker="o",
    markersize=3
)
plt.title("OPTICS Core Distance")
plt.xlabel("Data Point Index")
plt.ylabel("Core Distance")
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 6: Plot Reachability Distances in OPTICS Order
ordered_reachability = reachability[ordering]

plt.figure(figsize=(10, 5))
plt.plot(
    np.arange(len(ordered_reachability)),
    ordered_reachability,
    marker=".",
    markersize=4
)
plt.title("OPTICS Reachability Distance")
plt.xlabel("OPTICS Ordering")
plt.ylabel("Reachability Distance")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nCore and Reachability Distance Analysis Completed!")
