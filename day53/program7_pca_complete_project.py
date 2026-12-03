import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("PCA COMPLETE PROJECT")
print("--------------------")

print("\nOriginal Features:", X.shape[1])
print("Reduced Features:", X_pca.shape[1])

variance = sum(pca.explained_variance_ratio_) * 100

print("Variance Retained:", round(variance, 2), "%")

# Create reduced DataFrame
pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)

pca_df["Species"] = iris.target_names[y]

print("\nREDUCED DATASET")
print(pca_df.head())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train classifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("-----------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))

# Visualize PCA results
plt.figure(figsize=(9, 6))

for species in range(3):
    plt.scatter(
        X_pca[y == species, 0],
        X_pca[y == species, 1],
        label=iris.target_names[species]
    )

plt.title("Complete PCA Project - Iris Dataset")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)
plt.show()

print("\nPCA COMPLETE PROJECT FINISHED!")