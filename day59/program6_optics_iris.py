
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import OPTICS

# Step 1: Load Iris Dataset
iris = load_iris()
X = iris.data

# Step 2: Scale Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Apply OPTICS
model = OPTICS(
    min_samples=5,
    xi=0.05,
    min_cluster_size=0.1
)

labels = model.fit_predict(X_scaled)

# Step 4: Cluster Statistics
unique_clusters = set(labels)

n_clusters = len(unique_clusters) - (-1 in unique_clusters)
n_noise = np.sum(labels == -1)

print("OPTICS - IRIS DATASET")
print("-------------------------")
print("Dataset Shape:", X.shape)
print("Number of Clusters:", n_clusters)
print("Number of Noise Points:", n_noise)

# Step 5: Visualize Clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("OPTICS Clustering - Iris Dataset")
plt.xlabel("Scaled Sepal Length")
plt.ylabel("Scaled Sepal Width")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.tight_layout()
plt.show()

# Step 6: Cluster Details
print("\nCLUSTER DETAILS")
print("-------------------------")

for cluster in sorted(unique_clusters):

    count = np.sum(labels == cluster)

    if cluster == -1:
        print("Noise Points:", count)
    else:
        print(f"Cluster {cluster}: {count} samples")

print("\nOPTICS IRIS ANALYSIS COMPLETED!")
