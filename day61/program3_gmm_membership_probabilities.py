
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# Step 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.0,
    random_state=42
)

# Step 2: Train GMM Model
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

gmm.fit(X)

# Step 3: Calculate Membership Probabilities
probabilities = gmm.predict_proba(X)

# Step 4: Find Maximum Probability
max_probabilities = probabilities.max(axis=1)

# Step 5: Display Results
print("GMM MEMBERSHIP PROBABILITIES")
print("---------------------------")

for i in range(10):
    print(
        f"Data Point {i + 1}: "
        f"Probabilities = {np.round(probabilities[i], 3)}"
    )

print("\nAverage Membership Probability:",
      round(max_probabilities.mean(), 3))

# Step 6: Predict Cluster Labels
labels = gmm.predict(X)

# Step 7: Visualize Membership Probabilities
plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X[:, 0],
    X[:, 1],
    c=max_probabilities,
    cmap="viridis",
    s=55,
    vmin=0,
    vmax=1
)

plt.colorbar(
    scatter,
    label="Maximum Membership Probability"
)

plt.title("GMM Cluster Membership Probabilities")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()
