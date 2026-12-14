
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

# STEP 3: Get Reachability Information
reachability = model.reachability_[model.ordering_]
labels = model.labels_[model.ordering_]

# Replace infinite values for visualization
reachability_plot = np.where(
    np.isinf(reachability),
    np.nan,
    reachability
)

# STEP 4: Plot Reachability
plt.figure(figsize=(12, 6))

plt.plot(
    range(len(reachability_plot)),
    reachability_plot,
    color="blue",
    linewidth=1.5
)

plt.title("OPTICS Reachability Plot")
plt.xlabel("Ordered Data Points")
plt.ylabel("Reachability Distance")
plt.grid(True)

# STEP 5: Display Results
plt.tight_layout()
plt.show()

print("OPTICS REACHABILITY ANALYSIS")
print("----------------------------")
print("Total Data Points:", len(X))
print("Reachability Values:", len(reachability))
print("Detected Clusters:", len(set(labels) - {-1}))

print("\nReachability Plot Completed Successfully!")
