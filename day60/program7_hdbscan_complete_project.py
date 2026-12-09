
import numpy as np
import matplotlib.pyplot as plt
import hdbscan

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

# STEP 1: Generate Dataset
X, y = make_moons(
    n_samples=300,
    noise=0.08,
    random_state=42
)

# STEP 2: Scale Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("COMPLETE HDBSCAN CLUSTERING PROJECT")
print("-----------------------------------")
print("Dataset Shape:", X_scaled.shape)

# STEP 3: Apply HDBSCAN
model = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=5,
    prediction_data=True
)

labels = model.fit_predict(X_scaled)

# STEP 4: Calculate Cluster Information
unique_labels = sorted(set(labels))

cluster_count = len(unique_labels) - (1 if -1 in labels else 0)
noise_count = np.sum(labels == -1)

probabilities = model.probabilities_

print("\nFINAL CLUSTERING RESULTS")
print("------------------------")
print("Number of Clusters:", cluster_count)
print("Number of Noise Points:", noise_count)
print("Average Membership Probability:",
      round(np.mean(probabilities), 3))

# STEP 5: Display Cluster Details
print("\nCLUSTER DETAILS")
print("---------------")

for cluster in unique_labels:

    count = np.sum(labels == cluster)

    if cluster == -1:
        print("Noise Points:", count)
    else:
        print(f"Cluster {cluster}: {count} samples")

# STEP 6: Visualize Clusters
plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("Complete HDBSCAN Clustering Project")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(scatter, label="Cluster")
plt.grid(True)
plt.show()

# STEP 7: Visualize Membership Probabilities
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

plt.title("HDBSCAN Membership Probabilities")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(scatter, label="Membership Probability")
plt.grid(True)
plt.show()

# STEP 8: Final Project Summary
print("\nPROJECT SUMMARY")
print("----------------")
print("Algorithm: HDBSCAN")
print("Total Data Points:", len(X_scaled))
print("Detected Clusters:", cluster_count)
print("Detected Noise Points:", noise_count)
print("Project Status: Successfully Completed!")

print("\nHDBSCAN PROJECT COMPLETED SUCCESSFULLY!")
