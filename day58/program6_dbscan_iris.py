
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# Step 1: Load Dataset
iris = load_iris()
X = iris.data

# Step 2: Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Apply DBSCAN
model = DBSCAN(
    eps=0.8,
    min_samples=5
)

labels = model.fit_predict(X_scaled)

# Step 4: Count Clusters and Noise
clusters = set(labels)

n_clusters = len(clusters) - (
    1 if -1 in labels else 0
)

n_noise = list(labels).count(-1)

print("DBSCAN - IRIS DATASET")
print("---------------------")
print("Dataset Shape:", X.shape)
print("Number of Clusters:", n_clusters)
print("Number of Noise Points:", n_noise)

# Step 5: Visualize Clusters
plt.figure(figsize=(8, 5))

scatter = plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("DBSCAN Clustering - Iris Dataset")
plt.xlabel("Scaled Sepal Length")
plt.ylabel("Scaled Sepal Width")
plt.colorbar(scatter, label="Cluster")
plt.grid(True)
plt.show()

# Step 6: Display Cluster Sizes
print("\nCLUSTER DETAILS")

for cluster in sorted(clusters):
    count = sum(labels == cluster)

    if cluster == -1:
        print("Noise Points:", count)
    else:
        print(f"Cluster {cluster}: {count} samples")
