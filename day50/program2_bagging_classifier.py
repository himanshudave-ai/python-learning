
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

from sklearn.metrics import accuracy_score

# Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create base model
base_model = DecisionTreeClassifier(random_state=42)

# Create Bagging Classifier
bagging_model = BaggingClassifier(
    estimator=base_model,
    n_estimators=10,
    max_samples=0.8,
    bootstrap=True,
    random_state=42
)

# Train model
bagging_model.fit(X_train, y_train)

# Make predictions
predictions = bagging_model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("BAGGING CLASSIFIER")
print("------------------")
print("Total Test Samples:", len(y_test))
print("Number of Estimators:", len(bagging_model.estimators_))
print("Correct Predictions:", sum(predictions == y_test))
print("Incorrect Predictions:", sum(predictions != y_test))
print("Model Accuracy:", round(accuracy * 100, 2), "%")
