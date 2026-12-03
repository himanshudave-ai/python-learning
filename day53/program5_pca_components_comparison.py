import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("PCA COMPONENTS COMPARISON")
print("-------------------------")

# Compare different component counts
for n in range(1, 5):

    pca = PCA(n_components=n)

    X_pca = pca.fit_transform(X_scaled)

    variance = sum(pca.explained_variance_ratio_) * 100

    print(f"\nComponents: {n}")
    print("Reduced Dataset Shape:", X_pca.shape)
    print("Variance Retained:", round(variance, 2), "%")

print("\nPCA Comparison Completed!")