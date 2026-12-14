
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Apply OPTICS
model = OPTICS(
    min_samples=5,
    max_eps=np.inf
)

model.fit(X)

# STEP 3: Extract Clusters Using Xi
labels_xi = model.labels_

# STEP 4: Extract Clusters Using DBSCAN Method
labels_dbscan = model.cluster_hierarchy_  # Hierarchy information

# Create a second OPTICS model for DBSCAN extraction
model_dbscan = OPTICS(
    min_samples=5,
    max_eps=0.3,
    cluster_method="dbscan",
    eps=0.3
)

labels_dbscan = model_dbscan.fit_predict(X)

# STEP 5: Display Results
print("OPTICS CLUSTER EXTRACTION COMPARISON")
print("------------------------------------")

for name, labels in [
    ("Xi Method", labels_xi),
    ("DBSCAN Method", labels_dbscan)
]:
    clusters = set(labels) - {-1}
    noise = np.sum(labels == -1)

    print("\n", name)
    print("Number of Clusters:", len(clusters))
    print("Noise Points:", noise)

    if len(clusters) >= 2:
        score = silhouette_score(
            X[labels != -1],
            labels[labels != -1]
        )
        print("Silhouette Score:", round(score, 3))
    else:
        print("Silhouette Score: Not available")

# STEP 6: Visualize Comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    X[:, 0], X[:, 1],
    c=labels_xi,
    cmap="viridis",
    edgecolors="black"
)
axes[0].set_title("OPTICS - Xi Extraction")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")
axes[0].grid(True)

axes[1].scatter(
    X[:, 0], X[:, 1],
    c=labels_dbscan,
    cmap="viridis",
    edgecolors="black"
)
axes[1].set_title("OPTICS - DBSCAN Extraction")
axes[1].set_xlabel("Feature 1")
axes[1].set_ylabel("Feature 2")
axes[1].grid(True)

plt.suptitle("OPTICS Cluster Extraction Comparison")
plt.tight_layout()
plt.show()

print("\nOPTICS Cluster Extraction Completed Successfully!")
