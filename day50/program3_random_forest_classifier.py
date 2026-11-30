
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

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

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("RANDOM FOREST CLASSIFIER")
print("------------------------")

print("Total Test Samples:", len(y_test))
print("Number of Trees:", len(model.estimators_))

print("Correct Predictions:", sum(predictions == y_test))
print("Incorrect Predictions:", sum(predictions != y_test))

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))

# Feature importance
print("FEATURE IMPORTANCE")

for name, importance in zip(
    iris.feature_names,
    model.feature_importances_
):
    print(name, ":", round(importance, 4))
