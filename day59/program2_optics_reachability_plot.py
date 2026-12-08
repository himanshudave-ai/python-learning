
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# Step 1: Create Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Apply OPTICS
model = OPTICS(
    min_samples=10,
    xi=0.05,
    min_cluster_size=0.05
)

model.fit(X)

# Step 3: Get OPTICS Results
reachability = model.reachability_
ordering = model.ordering_
labels = model.labels_

# Step 4: Arrange Reachability Values
ordered_reachability = reachability[ordering]
ordered_labels = labels[ordering]

# Replace Infinite Values for Visualization
finite_values = ordered_reachability[
    ordered_reachability != float("inf")
]

max_value = max(finite_values)
ordered_reachability[
    ordered_reachability == float("inf")
] = max_value * 1.1

# Step 5: Display Results
print("OPTICS REACHABILITY ANALYSIS")
print("----------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(set(labels)) - (-1 in labels))
print("Noise Points:", sum(labels == -1))

# Step 6: Plot Reachability
plt.figure(figsize=(10, 5))

plt.scatter(
    range(len(ordered_reachability)),
    ordered_reachability,
    c=ordered_labels,
    cmap="rainbow",
    s=20
)

plt.title("OPTICS Reachability Plot")
plt.xlabel("Ordered Data Points")
plt.ylabel("Reachability Distance")
plt.colorbar(label="Cluster")
plt.grid(True)

plt.tight_layout()
plt.show()
