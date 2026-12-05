import umap
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# Load Iris Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Apply Standard Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply UMAP
reducer = umap.UMAP(
    n_components=2,
    random_state=42
)

X_umap = reducer.fit_transform(X_scaled)

# Display Results
print("UMAP WITH STANDARD SCALER")
print("-------------------------")

print("Original Shape:", X.shape)
print("Scaled Shape:", X_scaled.shape)
print("Reduced Shape:", X_umap.shape)

print("\nFirst 5 Scaled Data Points:")
print(X_scaled[:5])

print("\nFirst 5 UMAP Data Points:")
print(X_umap[:5])

print("\nUMAP Scaling Completed Successfully!")