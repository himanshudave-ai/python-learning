
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
import numpy as np

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply DBSCAN
model = DBSCAN(
    eps=0.2,
    min_samples=5
)

labels = model.fit_predict(X)

# STEP 3: Identify Core Samples
core_indices = model.core_sample_indices_
core_mask = np.zeros(len(X), dtype=bool)
core_mask[core_indices] = True

# STEP 4: Visualize Results
plt.figure(figsize=(9, 6))

plt.scatter(
    X[~core_mask, 0],
    X[~core_mask, 1],
    c=labels[~core_mask],
    cmap="viridis",
    s=25,
    marker="o",
    label="Border / Noise Points"
)

plt.scatter(
    X[core_mask, 0],
    X[core_mask, 1],
    c=labels[core_mask],
    cmap="viridis",
    s=55,
    marker="o",
    edgecolors="black",
    label="Core Points"
)

plt.title("DBSCAN Core Samples Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 5: Display Statistics
print("DBSCAN CORE SAMPLES ANALYSIS")
print("----------------------------")
print("Total Data Points:", len(X))
print("Core Samples:", len(core_indices))
print("Non-Core Samples:", len(X) - len(core_indices))
print("Number of Clusters:", len(set(labels) - {-1}))

print("\nCore Samples Analysis Completed!")
