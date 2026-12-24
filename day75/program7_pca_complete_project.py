
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error

# STEP 1: Generate Dataset
X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42
)

print("COMPLETE PCA PROJECT")
print("--------------------")
print("Original Dataset Shape:", X.shape)

# STEP 2: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 3: Standardize Data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# STEP 4: Apply PCA
pca = PCA(n_components=2)

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("\nPCA RESULTS")
print("-----------")
print("Reduced Training Shape:", X_train_pca.shape)
print("Reduced Testing Shape:", X_test_pca.shape)

print(
    "Explained Variance:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)

# STEP 5: Train Classification Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_pca, y_train)

predictions = model.predict(X_test_pca)

accuracy = accuracy_score(y_test, predictions)

print("\nCLASSIFICATION RESULTS")
print("----------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

# STEP 6: Reconstruct Data
X_reconstructed = pca.inverse_transform(X_train_pca)

reconstruction_error = mean_squared_error(
    X_train_scaled,
    X_reconstructed
)

print("\nRECONSTRUCTION RESULTS")
print("---------------------")
print("Mean Squared Error:", round(reconstruction_error, 4))

# STEP 7: Predict New Data
new_data = np.array([
    X_test[0],
    X_test[1],
    X_test[2]
])

new_data_scaled = scaler.transform(new_data)

new_data_pca = pca.transform(new_data_scaled)

new_predictions = model.predict(new_data_pca)

print("\nNEW DATA PREDICTIONS")
print("-------------------")

for i, prediction in enumerate(new_predictions):
    print(f"New Data Point {i + 1}: Class {prediction}")

# STEP 8: Visualize PCA Results
plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_train_pca[:, 0],
    X_train_pca[:, 1],
    c=y_train,
    cmap="viridis",
    edgecolor="black",
    alpha=0.8
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Complete PCA Project - Data Visualization")

plt.colorbar(scatter, label="Class")
plt.grid(True)

plt.tight_layout()
plt.show()

print("\nComplete PCA Project Finished Successfully!")
