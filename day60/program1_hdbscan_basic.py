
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
hdbscan_model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5
)

labels = hdbscan_model.fit_predict(X_scaled)

# Step 4: Count Clusters and Noise
unique_labels = set(labels)

cluster_count = len(unique_labels) - (1 if -1 in labels else 0)
noise_count = np.sum(labels == -1)

print("HDBSCAN CLUSTERING")
print("------------------")
print("Dataset Shape:", X.shape)
print("Number of Clusters:", cluster_count)
print("Number of Noise Points:", noise_count)

print("\nCLUSTER DETAILS")
print("----------------")

for cluster in sorted(unique_labels):
    count = np.sum(labels == cluster)

    if cluster == -1:
        print("Noise Points:", count)
    else:
        print(f"Cluster {cluster}: {count} samples")

# Step 5: Visualize Clusters
plt.figure(figsize=(8, 5))

scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("Basic HDBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(scatter, label="Cluster")
plt.grid(True)
plt.show()
