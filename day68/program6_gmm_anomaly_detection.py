
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Normal Data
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

# STEP 3: Train GMM
model = GaussianMixture(
    n_components=4,
    random_state=42
)

model.fit(X)

# STEP 4: Calculate Log Likelihood
scores = model.score_samples(X_all)

# STEP 5: Identify Anomalies
threshold = np.percentile(scores, 5)

anomaly_labels = scores < threshold

normal_points = X_all[~anomaly_labels]
detected_anomalies = X_all[anomaly_labels]

# STEP 6: Display Results
print("GMM ANOMALY DETECTION RESULTS")
print("-----------------------------")
print("Total Data Points:", len(X_all))
print("Normal Points:", len(normal_points))
print("Detected Anomalies:", len(detected_anomalies))
print("Anomaly Threshold:", round(threshold, 3))

# STEP 7: Visualize Results
plt.figure(figsize=(10, 7))

plt.scatter(
    normal_points[:, 0],
    normal_points[:, 1],
    color="blue",
    label="Normal Points"
)

plt.scatter(
    detected_anomalies[:, 0],
    detected_anomalies[:, 1],
    color="red",
    marker="x",
    s=100,
    label="Detected Anomalies"
)

plt.title("GMM Anomaly Detection")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)

plt.show()

print("\nGMM Anomaly Detection Completed Successfully!")
