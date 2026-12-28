
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Extraction Thresholds
eps_values = [0.10, 0.20, 0.30]

# STEP 3: Create Visualization
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# STEP 4: Apply OPTICS with DBSCAN Extraction
for ax, eps_value in zip(axes, eps_values):

    model = OPTICS(
        min_samples=5,
        max_eps=np.inf,
        cluster_method="dbscan",
        eps=eps_value
    )

    labels = model.fit_predict(X)

    clusters = set(labels) - {-1}
    noise_points = np.sum(labels == -1)

    print(f"\nExtraction eps: {eps_value}")
    print("Number of Clusters:", len(clusters))
    print("Noise Points:", noise_points)

    # STEP 5: Visualize Extracted Clusters
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=25,
        edgecolors="black",
        linewidths=0.3
    )

    ax.set_title(f"OPTICS Extraction eps = {eps_value}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

# STEP 6: Display Results
plt.suptitle("OPTICS Automatic Cluster Extraction")
plt.tight_layout()
plt.show()

print("\nOPTICS Automatic Extraction Completed Successfully!")
