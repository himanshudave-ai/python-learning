
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import OPTICS

# STEP 1: Create Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Scale Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("COMPLETE OPTICS CLUSTERING PROJECT")
print("=" * 40)
print("Dataset Shape:", X_scaled.shape)

# STEP 3: Apply OPTICS
model = OPTICS(
    min_samples=10,
    xi=0.05,
    min_cluster_size=0.05
)

labels = model.fit_predict(X_scaled)

# STEP 4: Calculate Cluster Statistics
unique_labels = set(labels)

n_clusters = len(unique_labels) - (-1 in unique_labels)
n_noise = np.sum(labels == -1)

print("\nFINAL CLUSTERING RESULTS")
print("-" * 40)
print("Number of Clusters:", n_clusters)
print("Number of Noise Points:", n_noise)

print("\nCLUSTER DETAILS")

for cluster in sorted(unique_labels):

    count = np.sum(labels == cluster)

    if cluster == -1:
        print("Noise Points:", count)
    else:
        print(f"Cluster {cluster}: {count} samples")

# STEP 5: Reachability Plot
ordering = model.ordering_
reachability = model.reachability_[ordering]
ordered_labels = labels[ordering]

plt.figure(figsize=(10, 5))

plt.scatter(
    range(len(reachability)),
    reachability,
    c=ordered_labels,
    cmap="rainbow",
    s=20
)

plt.title("OPTICS Reachability Plot")
plt.xlabel("Ordered Data Points")
plt.ylabel("Reachability Distance")
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 6: Final Clustering Visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("Complete OPTICS Clustering Project")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 7: Compare Different Xi Values
xi_values = [0.01, 0.03, 0.05, 0.10]

print("\nXI PARAMETER COMPARISON")
print("-" * 40)

for xi_value in xi_values:

    optics_model = OPTICS(
        min_samples=10,
        xi=xi_value,
        min_cluster_size=0.05
    )

    result = optics_model.fit_predict(X_scaled)

    cluster_count = len(set(result)) - (-1 in result)
    noise_count = np.sum(result == -1)

    print(
        f"Xi = {xi_value:.2f} | "
        f"Clusters = {cluster_count} | "
        f"Noise = {noise_count}"
    )

print("\nOPTICS PROJECT COMPLETED SUCCESSFULLY!")
