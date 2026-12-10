
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# STEP 1: Generate Dataset
X, _ = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# STEP 2: Scale Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Train GMM Model
gmm = GaussianMixture(
    n_components=3,
    covariance_type="full",
    random_state=42
)

gmm.fit(X_scaled)

# STEP 4: Predict Clusters
labels = gmm.predict(X_scaled)

# STEP 5: Calculate Membership Probabilities
probabilities = gmm.predict_proba(X_scaled)
max_probabilities = np.max(probabilities, axis=1)

# STEP 6: Model Evaluation
silhouette = silhouette_score(X_scaled, labels)
aic = gmm.aic(X_scaled)
bic = gmm.bic(X_scaled)

# STEP 7: Print Cluster Information
print("COMPLETE GMM CLUSTERING PROJECT")
print("--------------------------------")

print("Total Data Points:", len(X_scaled))
print("Number of Clusters:", len(np.unique(labels)))

for cluster in range(3):
    count = np.sum(labels == cluster)
    print(f"Cluster {cluster}: {count} samples")

print("\nMODEL EVALUATION")
print("----------------")
print("Silhouette Score:", round(silhouette, 3))
print("AIC Score:", round(aic, 2))
print("BIC Score:", round(bic, 2))

print(
    "Average Membership Probability:",
    round(np.mean(max_probabilities), 3)
)

# STEP 8: Visualize Clusters
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=45
)

plt.title("GMM Cluster Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

# STEP 9: Visualize Membership Probabilities
plt.subplot(1, 2, 2)

scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=max_probabilities,
    cmap="viridis",
    s=45,
    vmin=0,
    vmax=1
)

plt.colorbar(
    scatter,
    label="Maximum Membership Probability"
)

plt.title("GMM Membership Probabilities")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.tight_layout()
plt.show()

# STEP 10: Final Project Summary
print("\nGMM PROJECT COMPLETED SUCCESSFULLY!")
