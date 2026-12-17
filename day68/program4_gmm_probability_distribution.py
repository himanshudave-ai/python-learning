
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.60,
    random_state=42
)

# STEP 2: Create and Train GMM Model
model = GaussianMixture(
    n_components=4,
    random_state=42
)

model.fit(X)

# STEP 3: Calculate Membership Probabilities
probabilities = model.predict_proba(X)

# STEP 4: Get Most Probable Cluster
labels = model.predict(X)

# STEP 5: Display Probability Results
print("GMM PROBABILITY DISTRIBUTION")
print("----------------------------")
print("Total Data Points:", len(X))
print("Number of Components:", model.n_components)

print("\nProbability of First 10 Data Points:")
for i in range(10):
    print(
        f"Point {i + 1}:",
        np.round(probabilities[i], 3)
    )

# STEP 6: Calculate Average Probability
average_probability = np.mean(
    np.max(probabilities, axis=1)
)

print(
    "\nAverage Maximum Membership Probability:",
    round(average_probability, 3)
)

# STEP 7: Visualize Probability Distribution
plt.figure(figsize=(10, 7))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=probabilities.max(axis=1),
    cmap="viridis",
    s=50,
    edgecolors="black"
)

plt.colorbar(label="Maximum Membership Probability")

plt.title("GMM Cluster Membership Probability")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)

plt.show()

print("\nGMM Probability Analysis Completed!")
