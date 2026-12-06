
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Standardize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans.fit(X_scaled)

# Get Cluster Labels
labels = kmeans.labels_

# Display Results
print("K-MEANS ON IRIS DATASET")
print("-----------------------")
print("Original Dataset Shape:", X.shape)
print("Number of Clusters:", len(set(labels)))

print("\nFirst 10 Cluster Labels:")
print(labels[:10])

print("\nCluster Centers:")
print(kmeans.cluster_centers_)

print("\nInertia:", round(kmeans.inertia_, 2))

# Visualize First Two Features
plt.figure(figsize=(9, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("K-Means Clustering - Iris Dataset")
plt.xlabel("Scaled Feature 1")
plt.ylabel("Scaled Feature 2")
plt.grid(True)
plt.show()

print("\nIris K-Means Clustering Completed!")
