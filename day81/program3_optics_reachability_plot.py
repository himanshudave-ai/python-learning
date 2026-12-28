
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

# STEP 2: Fit OPTICS Model
model = OPTICS(
    min_samples=5,
    xi=0.05,
    min_cluster_size=0.05
)

model.fit(X)

# STEP 3: Extract OPTICS Ordering and Reachability
ordering = model.ordering_
reachability = model.reachability_[ordering]

# STEP 4: Handle Infinite Values for Analysis
finite_mask = np.isfinite(reachability)
finite_values = reachability[finite_mask]

print("OPTICS REACHABILITY PLOT ANALYSIS")
print("--------------------------------")
print("Total Data Points:", len(X))
print("Finite Reachability Values:", len(finite_values))
print("Infinite Reachability Values:", np.isinf(reachability).sum())

if len(finite_values) > 0:
    print("Minimum Reachability:", round(finite_values.min(), 4))
    print("Maximum Reachability:", round(finite_values.max(), 4))
    print("Average Reachability:", round(finite_values.mean(), 4))

# STEP 5: Plot Reachability Values
plt.figure(figsize=(12, 6))

colors = np.where(finite_mask, "steelblue", "red")

plt.bar(
    np.arange(len(reachability)),
    np.where(finite_mask, reachability, 0),
    color=colors,
    width=1.0
)

plt.title("OPTICS Reachability Plot Analysis")
plt.xlabel("Points in OPTICS Ordering")
plt.ylabel("Reachability Distance")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# STEP 6: Display Cluster Valleys Concept
print("\nINTERPRETATION:")
print("Low reachability values indicate dense neighborhoods.")
print("High reachability values indicate separation between dense regions.")
print("Cluster boundaries can often be observed as rises in the plot.")

print("\nReachability Plot Analysis Completed Successfully!")
