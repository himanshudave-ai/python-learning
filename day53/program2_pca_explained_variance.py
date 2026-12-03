
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load dataset
iris = load_iris()
X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=4)
pca.fit(X_scaled)

# Explained variance
explained_variance = pca.explained_variance_ratio_

# Cumulative explained variance
cumulative_variance = explained_variance.cumsum()

# Display results
results = pd.DataFrame({
    "Principal Component": [
        "PC1", "PC2", "PC3", "PC4"
    ],
    "Explained Variance": explained_variance,
    "Cumulative Variance": cumulative_variance
})

print("PCA EXPLAINED VARIANCE")
print("----------------------")
print(results.round(4))

print("\nTotal Explained Variance:")
print(round(sum(explained_variance) * 100, 2), "%")

print("\nVariance Analysis Completed!")
