
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import OPTICS

# STEP 1: Generate Normal Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.06,
    random_state=42
)

# STEP 2: Add Artificial Outliers
rng = np.random.default_rng(42)

outliers = rng.uniform(
    low=[2.5, 1.5],
    high=[3.5, 2.5],
    size=(15, 2)
)

X_combined = np.vstack([X, outliers])

# STEP 3: Fit OPTICS Model
model = OPTICS(
    min_samples=8,
    max_eps=1.0,
    cluster_method="xi",
    xi=0.05
)

model.fit(X_combined)

# STEP 4: Extract Reachability Distances
reachability = model.reachability_.copy()
ordering = model.ordering_

# First point in OPTICS ordering has no predecessor.
# Exclude it from anomaly scoring.
first_point = ordering[0]
reachability[first_point] = np.nan

# STEP 5: Identify Anomaly Candidates
finite_mask = np.isfinite(reachability)
finite_values = reachability[finite_mask]

threshold = np.percentile(finite_values, 95)

anomaly_mask = (
    (~finite_mask) |
    (reachability >= threshold)
)

anomaly_mask[first_point] = False

# STEP 6: Display Analysis
print("OPTICS ANOMALY DETECTION RESULTS")
print("--------------------------------")
print("Total Data Points:", len(X_combined))
print("Artificial Outliers Added:", len(outliers))
print("Reachability Threshold:", round(threshold, 4))
print("Detected Anomaly Candidates:", anomaly_mask.sum())

# STEP 7: Visualize Normal Points and Anomalies
plt.figure(figsize=(10, 7))

plt.scatter(
    X_combined[~anomaly_mask, 0],
    X_combined[~anomaly_mask, 1],
    color="steelblue",
    label="Normal / Not Flagged",
    s=35
)

plt.scatter(
    X_combined[anomaly_mask, 0],
    X_combined[anomaly_mask, 1],
    color="red",
    marker="X",
    label="Anomaly Candidates",
    s=80
)

plt.title("OPTICS Reachability-Based Anomaly Detection")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nOPTICS Anomaly Detection Completed Successfully!")
