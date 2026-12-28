
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS
import numpy as np

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Define Xi Values
xi_values = [0.03, 0.05, 0.10]

# STEP 3: Create Visualization
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# STEP 4: Apply OPTICS with Different Xi Values
for ax, xi_value in zip(axes, xi_values):

    model = OPTICS(
        min_samples=5,
        xi=xi_value,
        min_cluster_size=0.05,
        cluster_method="xi"
    )

    labels = model.fit_predict(X)

    clusters = set(labels) - {-1}
    noise_points = np.sum(labels == -1)

    print(f"\nXi Value: {xi_value}")
    print("Number of Clusters:", len(clusters))
    print("Noise Points:", noise_points)

    # STEP 5: Plot Extracted Clusters
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="viridis",
        s=25,
        edgecolors="black",
        linewidths=0.3
    )

    ax.set_title(f"OPTICS Xi = {xi_value}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True)

# STEP 6: Display Results
plt.suptitle("OPTICS Xi Cluster Extraction Comparison")
plt.tight_layout()
plt.show()

print("\nOPTICS Xi Extraction Completed Successfully!")
