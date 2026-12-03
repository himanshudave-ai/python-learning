
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

print("ORIGINAL DATASET")
print(X.head())

# Apply PCA
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X)

# Convert result into DataFrame
pca_df = pd.DataFrame(
    X_pca,
    columns=["Principal Component 1", "Principal Component 2"]
)

print("\nDATA AFTER PCA")
print(pca_df.head())

print("\nOriginal Features:", X.shape[1])
print("Reduced Features:", X_pca.shape[1])

print("\nPCA Completed Successfully!")
