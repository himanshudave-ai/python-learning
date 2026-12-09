
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

# Step 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# Step 2: Scale Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Apply HDBSCAN
model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5,
    prediction_data=True
)

labels = model.fit_predict(X_scaled)

# Step 4: Get Membership Probabilities
probabilities = model.probabilities_

# Step 5: Calculate Cluster Information
cluster_count = len(set(labels)) - (1 if -1 in labels else 0)
noise_count = np.sum(labels == -1)

print("HDBSCAN CLUSTER PROBABILITIES")
print("-----------------------------")
print("Total Data Points:", len(X_scaled))
print("Number of Clusters:", cluster_count)
print("Noise Points:", noise_count)

print("\nPROBABILITY DETAILS")
print("-------------------")
print("Average Probability:", round(np.mean(probabilities), 3))
print("Minimum Probability:", round(np.min(probabilities), 3))
print("Maximum Probability:", round(np.max(probabilities), 3))

# Step 6: Visualize Membership Strength
plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=probabilities,
    cmap="viridis",
    s=50,
    vmin=0,
    vmax=1
)

plt.title("HDBSCAN Cluster Membership Probabilities")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(scatter, label="Membership Probability")
plt.grid(True)
plt.show()

print("\nCLUSTER PROBABILITY ANALYSIS COMPLETED!")
