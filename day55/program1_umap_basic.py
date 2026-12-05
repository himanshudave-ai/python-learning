import umap
from sklearn.datasets import load_iris

# Load Iris Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Apply UMAP
reducer = umap.UMAP(
    n_components=2,
    random_state=42
)

X_umap = reducer.fit_transform(X)

# Display Results
print("ORIGINAL DATASET")
print("----------------")
print("Shape:", X.shape)

print("\nDATA AFTER UMAP")
print("---------------")
print("Shape:", X_umap.shape)

print("\nFirst 5 Reduced Data Points:")
print(X_umap[:5])

print("\nUMAP Completed Successfully!")