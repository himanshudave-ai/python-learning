
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Add Artificial Anomalies
np.random.seed(42)

anomalies = np.random.uniform(
    low=-12,
    high=12,
    size=(20, 2)
)

X_all = np.vstack([X, anomalies])

# STEP 3: Train GMM Model
model = GaussianMixture(
    n_components=4,
    covariance_type="full",
    random_state=42
)

model.fit(X)

labels = model.predict(X)
probabilities = model.predict_proba(X)
scores = model.score_samples(X_all)

# STEP 4: Model Evaluation
score = silhouette_score(X, labels)

aic = model.aic(X)
bic = model.bic(X)

# STEP 5: Anomaly Detection
threshold = np.percentile(scores, 5)
anomaly_labels = scores < threshold

normal_points = X_all[~anomaly_labels]
detected_anomalies = X_all[anomaly_labels]

# STEP 6: Cluster Information
clusters = sorted(set(labels))

print("COMPLETE GMM CLUSTERING PROJECT")
print("--------------------------------")

print("Total Training Points:", len(X))
print("Total Data Points:", len(X_all))
print("Number of Clusters:", len(clusters))

for cluster in clusters:
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nMODEL PERFORMANCE")
print("-----------------")
print("Silhouette Score:", round(score, 3))
print("AIC Score:", round(aic, 2))
print("BIC Score:", round(bic, 2))

print("\nPROBABILITY ANALYSIS")
print("--------------------")
print(
    "Average Membership Probability:",
    round(np.mean(np.max(probabilities, axis=1)), 3)
)

print("\nANOMALY DETECTION")
print("-----------------")
print("Normal Points:", len(normal_points))
print("Potential Anomalies:", len(detected_anomalies))

# STEP 7: Create Visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: GMM Clustering
axes[0, 0].scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="viridis",
    edgecolors="black"
)

axes[0, 0].scatter(
    model.means_[:, 0],
    model.means_[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Gaussian Means"
)

axes[0, 0].set_title("GMM Clustering")
axes[0, 0].legend()
axes[0, 0].grid(True)

# Plot 2: Membership Probability
axes[0, 1].scatter(
    X[:, 0],
    X[:, 1],
    c=np.max(probabilities, axis=1),
    cmap="viridis",
    edgecolors="black"
)

axes[0, 1].set_title("Cluster Membership Probability")
axes[0, 1].grid(True)

# Plot 3: Anomaly Detection
axes[1, 0].scatter(
    normal_points[:, 0],
    normal_points[:, 1],
    color="blue",
    label="Normal Points"
)

axes[1, 0].scatter(
    detected_anomalies[:, 0],
    detected_anomalies[:, 1],
    color="red",
    marker="x",
    s=100,
    label="Potential Anomalies"
)

axes[1, 0].set_title("GMM Anomaly Detection")
axes[1, 0].legend()
axes[1, 0].grid(True)

# Plot 4: Cluster Distribution
cluster_counts = [
    np.sum(labels == cluster)
    for cluster in clusters
]

axes[1, 1].bar(
    clusters,
    cluster_counts
)

axes[1, 1].set_title("Cluster Distribution")
axes[1, 1].set_xlabel("Cluster")
axes[1, 1].set_ylabel("Number of Samples")
axes[1, 1].grid(True)

plt.suptitle("Complete GMM Clustering Project")
plt.tight_layout()
plt.show()

print("\nGMM PROJECT COMPLETED SUCCESSFULLY!")
