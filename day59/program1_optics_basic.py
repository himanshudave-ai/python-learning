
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

labels = model.fit_predict(X)

# Step 3: Display Results
clusters = set(labels)

print("OPTICS CLUSTERING")
print("-----------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters) - (-1 in clusters))
print("Number of Noise Points:", sum(labels == -1))

for cluster in sorted(clusters):
    count = sum(labels == cluster)

    if cluster == -1:
        print("Noise Points:", count)
    else:
        print(f"Cluster {cluster}: {count} samples")

# Step 4: Visualize Clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("Basic OPTICS Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.show()
