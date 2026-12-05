
import umap
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# Step 1: Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Step 2: Standardize the Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Apply UMAP
reducer = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    random_state=42
)

X_umap = reducer.fit_transform(X_scaled)

# Step 4: Display Dataset Information
print("COMPLETE UMAP PROJECT")
print("---------------------")
print("Original Dataset Shape:", X.shape)
print("Reduced Dataset Shape:", X_umap.shape)
print("Number of Species:", len(iris.target_names))

print("\nFirst 5 UMAP Data Points:")
print(X_umap[:5])

# Step 5: Visualize UMAP Results
colors = ["blue", "orange", "green"]

plt.figure(figsize=(10, 7))

for i, name in enumerate(iris.target_names):
    plt.scatter(
        X_umap[y == i, 0],
        X_umap[y == i, 1],
        color=colors[i],
        label=name
    )

plt.title("Complete UMAP Project - Iris Dataset")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nUMAP Project Completed Successfully!")
