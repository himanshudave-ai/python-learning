
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.8,
    random_state=42
)

# STEP 2: Train GMM Model
model = GaussianMixture(
    n_components=4,
    covariance_type="full",
    random_state=42
)

model.fit(X)

labels = model.predict(X)
centers = model.means_

# STEP 3: Display Results
print("COMPLETE GAUSSIAN MIXTURE MODEL PROJECT")
print("---------------------------------------")

print("Total Data Points:", len(X))
print("Number of Components:", model.n_components)
print("Number of Clusters:", len(np.unique(labels)))
print("AIC Score:", round(model.aic(X), 2))
print("BIC Score:", round(model.bic(X), 2))

print("\nCLUSTER DISTRIBUTION")

for cluster in np.unique(labels):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

# STEP 4: Predict New Data
new_points = np.array([
    [-8.5, 7.0],
    [-2.5, 9.0],
    [4.8, 2.0],
    [-7.0, -7.0],
    [0.0, 0.0]
])

predictions = model.predict(new_points)
probabilities = model.predict_proba(new_points)

print("\nNEW DATA PREDICTIONS")

for point, cluster, probability in zip(
    new_points, predictions, probabilities
):
    confidence = np.max(probability) * 100

    print(
        f"Point {point} --> Cluster {cluster} "
        f"| Confidence: {confidence:.2f}%"
    )

# STEP 5: Create Complete Visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: GMM Clustering
axes[0, 0].scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    edgecolors="black",
    alpha=0.7
)

axes[0, 0].scatter(
    centers[:, 0], centers[:, 1],
    marker="X",
    s=250,
    c="red",
    edgecolors="black",
    label="GMM Centers"
)

axes[0, 0].set_title("GMM Clustering")
axes[0, 0].legend()
axes[0, 0].grid(True)

# Plot 2: Cluster Distribution
unique, counts = np.unique(labels, return_counts=True)

axes[0, 1].bar(unique, counts)
axes[0, 1].set_title("Cluster Distribution")
axes[0, 1].set_xlabel("Cluster")
axes[0, 1].set_ylabel("Number of Samples")
axes[0, 1].grid(axis="y")

# Plot 3: AIC and BIC Comparison
components = range(1, 9)
aic_scores = []
bic_scores = []

for n in components:
    temp_model = GaussianMixture(
        n_components=n,
        random_state=42
    )

    temp_model.fit(X)

    aic_scores.append(temp_model.aic(X))
    bic_scores.append(temp_model.bic(X))

axes[1, 0].plot(
    components, aic_scores,
    marker="o", label="AIC"
)

axes[1, 0].plot(
    components, bic_scores,
    marker="s", label="BIC"
)

axes[1, 0].set_title("AIC and BIC Comparison")
axes[1, 0].set_xlabel("Components")
axes[1, 0].set_ylabel("Score")
axes[1, 0].legend()
axes[1, 0].grid(True)

# Plot 4: New Data Prediction
axes[1, 1].scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    alpha=0.4
)

axes[1, 1].scatter(
    new_points[:, 0],
    new_points[:, 1],
    marker="*",
    s=250,
    c="red",
    edgecolors="black",
    label="New Data"
)

axes[1, 1].set_title("New Data Prediction")
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.suptitle(
    "Complete Gaussian Mixture Model Project",
    fontsize=16
)

plt.tight_layout()
plt.show()

print("\nComplete GMM Project Finished Successfully!")
