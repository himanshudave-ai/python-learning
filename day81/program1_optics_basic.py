
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Create OPTICS Model
model = OPTICS(
    min_samples=5,
    xi=0.05,
    min_cluster_size=0.05
)

# STEP 3: Fit Model and Predict Clusters
labels = model.fit_predict(X)

# STEP 4: Count Clusters and Noise
clusters = set(labels) - {-1}
noise_points = (labels == -1).sum()

# STEP 5: Visualize Clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap="viridis",
    s=45,
    edgecolors="black"
)

plt.title("Basic OPTICS Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster Label")
plt.grid(True)
plt.tight_layout()
plt.show()

# STEP 6: Display Results
print("BASIC OPTICS CLUSTERING RESULTS")
print("--------------------------------")
print("Total Data Points:", len(X))
print("Number of Clusters:", len(clusters))
print("Noise Points:", noise_points)
print("Cluster Labels:", sorted(clusters))

print("\nOPTICS Clustering Completed Successfully!")
