
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Normal Data
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=0.7,
    random_state=42
)

# STEP 2: Add Artificial Anomalies
rng = np.random.default_rng(42)

anomalies = rng.uniform(
    low=-12,
    high=12,
    size=(15, 2)
)

X_all = np.vstack([X, anomalies])

# STEP 3: Train GMM on Normal Data
gmm = GaussianMixture(
    n_components=3,
    covariance_type="full",
    random_state=42
)

gmm.fit(X)

# STEP 4: Calculate Log Likelihood
scores = gmm.score_samples(X_all)

# STEP 5: Identify Anomalies
threshold = np.percentile(gmm.score_samples(X), 2)

predictions = scores < threshold

normal_points = X_all[~predictions]
anomaly_points = X_all[predictions]

# STEP 6: Display Results
print("GMM ANOMALY DETECTION RESULTS")
print("-----------------------------")
print("Total Data Points:", len(X_all))
print("Normal Points:", len(normal_points))
print("Detected Anomalies:", len(anomaly_points))
print("Log Likelihood Threshold:", round(threshold, 3))

# STEP 7: Visualize Results
plt.figure(figsize=(9, 6))

plt.scatter(
    normal_points[:, 0],
    normal_points[:, 1],
    color="green",
    label="Normal Points",
    s=40
)

plt.scatter(
    anomaly_points[:, 0],
    anomaly_points[:, 1],
    color="red",
    marker="X",
    label="Detected Anomalies",
    s=80
)

plt.title("GMM-Based Anomaly Detection")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nAnomaly Detection Completed Successfully!")
