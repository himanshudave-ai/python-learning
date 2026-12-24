
import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# STEP 1: Generate Sample Dataset
X, y = make_classification(
    n_samples=300,
    n_features=5,
    n_informative=4,
    n_redundant=1,
    random_state=42
)

# STEP 2: Display Original Dataset
print("ORIGINAL DATASET")
print("----------------")
print("Original Shape:", X.shape)

# STEP 3: Standardize Dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 4: Apply PCA
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# STEP 5: Display PCA Results
print("\nPCA RESULTS")
print("-----------")

print("Reduced Shape:", X_pca.shape)
print("Principal Components:")
print(pca.components_)

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print(
    "\nTotal Explained Variance:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)

print("\nPCA Implementation Completed Successfully!")
