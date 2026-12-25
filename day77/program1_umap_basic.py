
import numpy as np
import umap

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# STEP 1: Generate Dataset
X, y = make_blobs(
    n_samples=300,
    centers=4,
    n_features=5,
    cluster_std=1.5,
    random_state=42
)

# STEP 2: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 3: Create UMAP Model
model = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42
)

# STEP 4: Apply UMAP
X_umap = model.fit_transform(X_scaled)

# STEP 5: Display Results
print("BASIC UMAP RESULTS")
print("--------------------------")

print("Original Dataset Shape:", X.shape)
print("Reduced Dataset Shape:", X_umap.shape)

print("\nFirst 5 UMAP Coordinates:")
print(X_umap[:5])

print("\nUMAP Implementation Completed Successfully!")
