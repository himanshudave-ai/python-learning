
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

# Load Iris Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Standardize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply Agglomerative Clustering
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

labels = model.fit_predict(X_scaled)

# Display Results
print("HIERARCHICAL CLUSTERING - IRIS DATASET")
print("--------------------------------------")

print("Dataset Shape:", X.shape)
print("Number of Clusters:", len(set(labels)))

print("\nFirst 15 Cluster Labels:")
print(labels[:15])

# Visualize Clusters
plt.figure(figsize=(8, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

plt.title("Hierarchical Clustering - Iris Dataset")
plt.xlabel("Scaled Sepal Length")
plt.ylabel("Scaled Sepal Width")
plt.grid(True)

plt.show()

print("\nIris Clustering Completed Successfully!")
