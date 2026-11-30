
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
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

# Create Gradient Boosting model
model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("GRADIENT BOOSTING CLASSIFIER")
print("----------------------------")

print("Total Test Samples:", len(y_test))
print("Number of Estimators:", model.n_estimators)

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
