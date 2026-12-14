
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

labels = model.fit_predict(X)

# STEP 3: Separate Cluster and Noise Points
noise_mask = labels == -1
cluster_mask = labels != -1

# STEP 4: Visualize Clusters
plt.figure(figsize=(10, 7))

plt.scatter(
    X[cluster_mask, 0],
    X[cluster_mask, 1],
    c=labels[cluster_mask],
    cmap="viridis",
    s=50,
    edgecolors="black",
    label="Cluster Points"
)

plt.scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    color="red",
    marker="x",
    s=70,
    label="Noise Points"
)

plt.title("OPTICS Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.colorbar(label="Cluster")
plt.tight_layout()
plt.show()

print("OPTICS Visualization Completed Successfully!")
print("Total Clusters:", len(set(labels) - {-1}))
print("Noise Points:", np.sum(noise_mask))
